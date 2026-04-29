/*
 * Simplified version of single_query_cached_kv_attention_kernel
 * with all template constants substituted for easy understanding.
 *
 * Configuration: BLOCK_SIZE=4, NUM_THREADS=32, HEAD_SIZE=128, FP16 (uint16_t)
 *
 * Derived constants:
 *   QK_GROUP_SIZE            = MAX(32/4, 1)           = 8
 *   NUM_QK_GROUPS            = 32 / 8                 = 4
 *   NUM_TOKENS_PER_QK_GROUP  = ceil(4/32)             = 1
 *   NUM_WARPS                = 32 / 32                = 1
 *   VEC_SIZE                 = MAX(16/(8*2), 1)       = 1
 *   Q_vec / K_vec            = Vec<uint16_t, 1>::Type = uint16_t  (1 half element)
 *   NUM_HEAD_ELEMS_PER_THREAD= 128 / 8                = 16
 *   NUM_HEAD_VECS_PER_THREAD = 16 / 1                 = 16
 *   x                        = 16 / sizeof(uint16_t)  = 8
 *   V_VEC_SIZE               = MIN(16/2, 4)           = 4
 *   V_vec / L_vec            = Vec<uint16_t, 4>::Type = uint2  (4 half elements = 8 bytes)
 *   Float_L_vec              = FloatVec<uint2>::Type  = Float4_ (4 floats)
 *   NUM_V_VECS_PER_ROW       = 4 / 4                 = 1
 *   NUM_ROWS_PER_ITER        = 32 / 1                = 32
 *   NUM_ROWS_PER_THREAD      = ceil(128/32)           = 4
 *
 * Thread organization:
 *   1 warp (32 threads), divided into 4 QK groups of 8 threads each:
 *     QK group 0: thread  0~ 7
 *     QK group 1: thread  8~15
 *     QK group 2: thread 16~23
 *     QK group 3: thread 24~31
 */

// Grid: (num_heads, num_seqs)
// Block: 32 threads
__global__ void simplified_attention_kernel(
  uint16_t* __restrict__ out,             // [num_seqs, num_heads, 128]
  const uint16_t* __restrict__ q,         // [num_seqs, num_heads, 128]
  const uint16_t* __restrict__ k_cache,   // [num_blocks, num_kv_heads, 16, 4, 8]
                                          //   head_size/x=128/8=16, block_size=4, x=8
  const uint16_t* __restrict__ v_cache,   // [num_blocks, num_kv_heads, 128, 4]
  const int* __restrict__ head_mapping,   // [num_heads]
  const float scale,
  const int* __restrict__ block_tables,   // [num_seqs, max_num_blocks_per_seq]
  const int* __restrict__ context_lens,   // [num_seqs]
  const int max_num_blocks_per_seq,
  const float* __restrict__ alibi_slopes, // [num_heads]
  const int q_stride,
  const int kv_block_stride,
  const int kv_head_stride) {

  // ================================================================
  // Thread identity
  // ================================================================
  const int thread_idx = threadIdx.x;          // 0~31
  const int warp_idx = 0;                      // Only 1 warp, always 0
  const int lane = thread_idx;                 // Same as thread_idx (only 1 warp)

  const int qk_group_idx = thread_idx / 8;    // 0~3, which QK group this thread belongs to
  const int qk_group_offset = thread_idx % 8; // 0~7, offset within the QK group

  const int head_idx = blockIdx.x;
  const int num_heads = gridDim.x;
  const int kv_head_idx = head_mapping[head_idx];
  const int seq_idx = blockIdx.y;
  const float alibi_slope = alibi_slopes == nullptr ? 0.f : alibi_slopes[head_idx];

  // ================================================================
  // Phase 1: Load Query into shared memory
  // ================================================================
  // q_vecs[8][16]: 8 rows × 16 cols = 128 half elements = one full head
  //
  // Layout after loading:
  //   q_vecs[offset][i] = q_ptr[offset + i * 8]
  //   i.e., q_vecs[0][0..15] = q[0], q[8], q[16], ..., q[120]
  //         q_vecs[1][0..15] = q[1], q[9], q[17], ..., q[121]
  //         ...
  //         q_vecs[7][0..15] = q[7], q[15], q[23], ..., q[127]
  //
  // This interleaved layout ensures that during QK dot product,
  // each thread in a QK group holds 1/8 of the head elements.

  const uint16_t* q_ptr = q + seq_idx * q_stride + head_idx * 128;
  __shared__ uint16_t q_vecs[8][16];  // [QK_GROUP_SIZE][NUM_HEAD_VECS_PER_THREAD]

  // 32 threads, each iterates 4 times → 128 loads total
  // Thread t: qk_group_idx = t/8, qk_group_offset = t%8
  // Loop: i = qk_group_idx, qk_group_idx+4, qk_group_idx+8, qk_group_idx+12
  for (int i = qk_group_idx; i < 16; i += 4) {
    const int vec_idx = qk_group_offset + i * 8;
    q_vecs[qk_group_offset][i] = q_ptr[vec_idx];  // VEC_SIZE=1, so just a scalar load
  }
  __syncthreads();

  // ================================================================
  // Memory planning
  // ================================================================
  extern __shared__ char shared_mem[];
  float* logits = reinterpret_cast<float*>(shared_mem);  // Softmax logits (FP32)
  __shared__ float red_smem[2];  // 2 * NUM_WARPS = 2 * 1 = 2

  float qk_max = -FLT_MAX;

  const int* block_table = block_tables + seq_idx * max_num_blocks_per_seq;
  const int context_len = context_lens[seq_idx];
  const int num_blocks = (context_len + 3) / 4;  // ceil(context_len / BLOCK_SIZE)

  // ================================================================
  // Phase 2: Compute QK dot products (iterate over K blocks)
  // ================================================================
  // Only 1 warp → processes blocks sequentially (block_idx += 1)
  // Each block has 4 tokens
  // 4 QK groups handle 4 tokens in parallel (1 token per QK group)
  // Each QK group: 8 threads collaborate on a 128-dim dot product

  for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
    const int physical_block_number = block_table[block_idx];

    // NUM_TOKENS_PER_QK_GROUP = 1, so this loop runs once (i=0)
    // Each QK group handles one token:
    //   physical_block_offset = qk_group_idx % 4 = qk_group_idx (since qk_group_idx ∈ [0,3])
    const int physical_block_offset = qk_group_idx % 4;
    const int token_idx = block_idx * 4 + physical_block_offset;

    // Load K vector: each thread loads 16 half elements
    uint16_t k_vecs[16];  // NUM_HEAD_VECS_PER_THREAD = 16

    for (int j = 0; j < 16; j++) {
      // k_cache layout: [num_blocks, num_kv_heads, 16, 4, 8]
      //   Dimensions:    [block,      head,         head_size/x, block_size, x]
      //   where x=8, head_size/x=16
      //
      // k_ptr points to: k_cache[phys_block][kv_head][0][physical_block_offset][0]
      const uint16_t* k_ptr = k_cache + physical_block_number * kv_block_stride
                                       + kv_head_idx * kv_head_stride
                                       + physical_block_offset * 8;  // * x

      const int vec_idx = qk_group_offset + j * 8;  // Same interleaving as Q
      const int offset1 = vec_idx / 8;               // = j (which x-group)
      const int offset2 = vec_idx % 8;               // = qk_group_offset
      // Final address: k_ptr + offset1 * (BLOCK_SIZE * x) + offset2
      //              = k_ptr + j * 32 + qk_group_offset
      k_vecs[j] = *(k_ptr + offset1 * 32 + offset2);
    }

    // Compute dot product: 8 threads collaborate
    // Each thread computes partial sum of 16 elements
    float qk = 0.f;
    for (int j = 0; j < 16; j++) {
      qk += half_to_float(q_vecs[qk_group_offset][j]) * half_to_float(k_vecs[j]);
    }
    // Reduce across 8 threads in the QK group via __shfl_xor_sync
    // mask=4: threads 0↔4, 1↔5, 2↔6, 3↔7
    // mask=2: threads 0↔2, 1↔3
    // mask=1: threads 0↔1
    for (int mask = 4; mask >= 1; mask /= 2) {
      qk += __shfl_xor_sync(uint32_t(-1), qk, mask);
    }
    qk *= scale;

    // Add ALiBi bias
    qk += (alibi_slope != 0) ? alibi_slope * (token_idx - context_len + 1) : 0;

    // Only thread 0 of each QK group (qk_group_offset == 0) stores the result
    if (qk_group_offset == 0) {
      const bool mask = token_idx >= context_len;
      logits[token_idx] = mask ? 0.f : qk;
      qk_max = mask ? qk_max : fmaxf(qk_max, qk);
    }
  }

  // ================================================================
  // Phase 3a: Reduce qk_max across the warp
  // ================================================================
  // qk_group_offset==0 threads (thread 0,8,16,24) have their local qk_max.
  // Reduce within warp: mask from WARP_SIZE/2=16 down to QK_GROUP_SIZE=8
  //   mask=16: thread 0↔16, 8↔24
  //   mask=8:  thread 0↔8
  // After this, thread 0 has the global max.
  for (int mask = 16; mask >= 8; mask /= 2) {
    qk_max = fmaxf(qk_max, __shfl_xor_sync(uint32_t(-1), qk_max, mask));
  }

  // NUM_WARPS=1, so no cross-warp reduce needed.
  // Store to shared memory (trivial with 1 warp)
  if (lane == 0) {
    red_smem[0] = qk_max;
  }
  __syncthreads();

  // All threads read the max (NUM_WARPS=1, so only lane 0 reads)
  qk_max = (lane < 1) ? red_smem[lane] : -FLT_MAX;
  // No reduce loop needed (NUM_WARPS/2 = 0, loop doesn't execute)
  // Broadcast to all threads
  qk_max = __shfl_sync(uint32_t(-1), qk_max, 0);

  // ================================================================
  // Phase 3b: Compute exp and sum
  // ================================================================
  float exp_sum = 0.f;
  for (int i = thread_idx; i < context_len; i += 32) {
    float val = __expf(logits[i] - qk_max);
    logits[i] = val;
    exp_sum += val;
  }

  // block_sum with NUM_WARPS=1: just a warp-level reduce
  // Warp reduce sum:
  for (int mask = 16; mask >= 1; mask /= 2) {
    exp_sum += __shfl_xor_sync(uint32_t(-1), exp_sum, mask);
  }
  // With 1 warp, no shared memory exchange needed
  exp_sum = __shfl_sync(uint32_t(-1), exp_sum, 0);

  // ================================================================
  // Phase 3c: Normalize (softmax)
  // ================================================================
  const float inv_sum = __fdividef(1.f, exp_sum + 1e-6f);
  for (int i = thread_idx; i < context_len; i += 32) {
    logits[i] *= inv_sum;
  }
  __syncthreads();

  // ================================================================
  // Phase 4: Compute Attention × V
  // ================================================================
  // V_VEC_SIZE=4 (uint2 = 4 halfs = 8 bytes per load)
  // NUM_V_VECS_PER_ROW=1 → each thread loads the entire row (4 tokens) at once
  // NUM_ROWS_PER_ITER=32 → 32 threads cover 32 rows per iteration
  // NUM_ROWS_PER_THREAD=4 → each thread handles 4 rows
  //
  // Thread t handles rows: t, t+32, t+64, t+96
  //   e.g., thread 0 → rows 0, 32, 64, 96
  //         thread 31 → rows 31, 63, 95, 127

  float accs[4] = {0.f, 0.f, 0.f, 0.f};

  for (int block_idx = 0; block_idx < num_blocks; block_idx++) {
    const int physical_block_number = block_table[block_idx];

    // NUM_V_VECS_PER_ROW=1, so:
    //   physical_block_offset = (lane % 1) * 4 = 0
    //   token_idx = block_idx * 4 + 0
    const int token_idx = block_idx * 4;

    // Load logits for 4 tokens as uint2 (4 halfs)
    // First convert from float to half: logits[token_idx .. token_idx+3]
    // Float_L_vec = Float4_ = {float2 x, float2 y}
    Float4_ logits_float;
    logits_float.x = make_float2(logits[token_idx], logits[token_idx + 1]);
    logits_float.y = make_float2(logits[token_idx + 2], logits[token_idx + 3]);
    uint2 logits_vec;
    from_float(logits_vec, logits_float);  // Convert FP32 → FP16 (uint2)

    const uint16_t* v_ptr = v_cache + physical_block_number * kv_block_stride
                                     + kv_head_idx * kv_head_stride;

    for (int i = 0; i < 4; i++) {  // NUM_ROWS_PER_THREAD = 4
      const int row_idx = lane + i * 32;  // lane/1 + i*32
      if (row_idx < 128) {
        // v_cache layout: [num_blocks, num_kv_heads, 128, 4]
        // v_ptr[row_idx * 4 + 0..3] = V values for row_idx across 4 tokens
        const int offset = row_idx * 4;  // row_idx * BLOCK_SIZE + 0
        uint2 v_vec = *reinterpret_cast<const uint2*>(v_ptr + offset);

        // Mask out-of-context tokens in the last block
        if (block_idx == num_blocks - 1) {
          uint16_t* v_vec_ptr = reinterpret_cast<uint16_t*>(&v_vec);
          for (int j = 0; j < 4; j++) {
            v_vec_ptr[j] = (token_idx + j < context_len) ? v_vec_ptr[j] : uint16_t(0);
          }
        }

        // dot(logits_vec, v_vec): multiply 4 logit weights × 4 V values, sum up
        // Both are uint2 (4 halfs), dot returns float
        accs[i] += dot(logits_vec, v_vec);
      }
    }
  }

  // ================================================================
  // Phase 5: Warp-internal reduce (SKIPPED)
  // ================================================================
  // NUM_V_VECS_PER_ROW=1, so mask starts at 1/2=0, loop doesn't execute.
  // Each thread already has the complete result for its rows.

  // ================================================================
  // Phase 6: Cross-warp reduce (SKIPPED)
  // ================================================================
  // NUM_WARPS=1, so the loop `for(i=1; i>1; i/=2)` doesn't execute.

  __syncthreads();

  // ================================================================
  // Phase 7: Write output
  // ================================================================
  // warp_idx == 0 (the only warp), write directly
  // Each thread writes 4 elements (its 4 rows)
  // 32 threads × 4 = 128 elements = one full head ✓

  uint16_t* out_ptr = out + seq_idx * num_heads * 128 + head_idx * 128;
  for (int i = 0; i < 4; i++) {
    const int row_idx = lane + i * 32;
    if (row_idx < 128) {
      // lane % NUM_V_VECS_PER_ROW == lane % 1 == 0, always true
      from_float(*(out_ptr + row_idx), accs[i]);  // FP32 → FP16
    }
  }
}
