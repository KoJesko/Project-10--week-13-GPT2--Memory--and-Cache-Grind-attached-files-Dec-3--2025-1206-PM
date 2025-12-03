/*
 * GPT-2 Implementation - Cache-Optimized Version
 * ECE 5755 Modern Computer Systems and Architecture
 * 
 * Optimizations applied based on CacheGrind analysis:
 * 1. Contiguous memory layout (flat arrays instead of pointer-to-pointer)
 * 2. Loop tiling for better cache utilization
 * 3. Row-major access patterns in inner loops
 * 4. Memory alignment for SIMD operations
 * 5. Loop interchange to improve spatial locality
 * 6. Reduced memory allocations via buffer reuse
 */

#define _USE_MATH_DEFINES
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef INFINITY
#define INFINITY (1.0f/0.0f)
#endif

#define EPSILON 1e-5f
#define EMBEDDING_SIZE 768
#define NUM_BLOCKS 12
#define NUM_HEADS 12
#define HEAD_DIM (EMBEDDING_SIZE / NUM_HEADS)
#define VOCAB_SIZE 50257
#define MAX_POSITION_EMBEDDINGS 1024
#define MLP_HIDDEN_SIZE (EMBEDDING_SIZE * 4)

// Cache line size for alignment (typically 64 bytes on modern CPUs)
#define CACHE_LINE_SIZE 64
#define TILE_SIZE 64  // Tile size for blocking (optimized for L1 cache)

// Aligned memory allocation
#define ALIGNED_ALLOC(size) aligned_alloc(CACHE_LINE_SIZE, (((size) + CACHE_LINE_SIZE - 1) / CACHE_LINE_SIZE) * CACHE_LINE_SIZE)

/*
 * CACHE-OPTIMIZED DATA STRUCTURES
 * Using contiguous memory layout instead of pointer-to-pointer
 * This improves spatial locality and reduces cache misses
 */
typedef struct {
    float *weights;  // Contiguous: weights[fcOutputSize * fcInputSize], row-major
    float *biases;
    int fcInputSize;
    int fcOutputSize;
} LinearLayer;

typedef struct {
    LinearLayer q_mlp;
    LinearLayer k_mlp;
    LinearLayer v_mlp;
    LinearLayer first_block_MLP;
    LinearLayer second_block_MLP;
} BlockWeights;

typedef struct {
    float *wpe;      // Contiguous: wpe[MAX_POSITION_EMBEDDINGS * EMBEDDING_SIZE]
    float *wte;      // Contiguous: wte[VOCAB_SIZE * EMBEDDING_SIZE]
    BlockWeights *blocks;
    LinearLayer logits_mlp;
} GPT2Weights;

/*
 * CACHE-OPTIMIZED LINEAR LAYER
 * 
 * Key optimizations:
 * 1. Contiguous weight access (row-major layout)
 * 2. Loop tiling for L1 cache efficiency
 * 3. Accumulator variable to reduce memory writes
 * 4. SIMD vectorization with AVX2
 */
static inline void linear_tiled(float * restrict output, 
                                const float * restrict input, 
                                const float * restrict weights, 
                                const float * restrict biases,
                                int inputSize, int outputSize) {
    // Initialize output with biases
    memcpy(output, biases, outputSize * sizeof(float));
    
    // Tiled matrix-vector multiplication for cache efficiency
    // Process in tiles that fit in L1 cache
    for (int i = 0; i < outputSize; i += TILE_SIZE) {
        int i_end = (i + TILE_SIZE < outputSize) ? i + TILE_SIZE : outputSize;
        
        for (int j = 0; j < inputSize; j += TILE_SIZE) {
            int j_end = (j + TILE_SIZE < inputSize) ? j + TILE_SIZE : inputSize;
            
            // Process tile
            for (int ii = i; ii < i_end; ii++) {
                float sum = 0.0f;
                const float *w_row = &weights[ii * inputSize + j];
                
                int jj = 0;
                #ifdef __AVX2__
                __m256 vsum = _mm256_setzero_ps();
                for (; jj <= (j_end - j) - 8; jj += 8) {
                    __m256 vin = _mm256_loadu_ps(&input[j + jj]);
                    __m256 vw = _mm256_loadu_ps(&w_row[jj]);
                    vsum = _mm256_fmadd_ps(vin, vw, vsum);
                }
                // Horizontal sum
                __m128 vlow = _mm256_castps256_ps128(vsum);
                __m128 vhigh = _mm256_extractf128_ps(vsum, 1);
                vlow = _mm_add_ps(vlow, vhigh);
                __m128 shuf = _mm_movehdup_ps(vlow);
                __m128 sums = _mm_add_ps(vlow, shuf);
                shuf = _mm_movehl_ps(shuf, sums);
                sums = _mm_add_ss(sums, shuf);
                sum = _mm_cvtss_f32(sums);
                #endif
                
                // Scalar remainder
                for (; jj < j_end - j; jj++) {
                    sum += input[j + jj] * w_row[jj];
                }
                output[ii] += sum;
            }
        }
    }
}

// Wrapper for malloc-based interface
float *linear(const float *input, const float *weights, const float *biases, 
              int inputSize, int outputSize) {
    float *output = (float *)ALIGNED_ALLOC(outputSize * sizeof(float));
    linear_tiled(output, input, weights, biases, inputSize, outputSize);
    return output;
}

/*
 * CACHE-OPTIMIZED SCALED DOT-PRODUCT ATTENTION
 * 
 * Optimizations:
 * 1. Contiguous 2D array access
 * 2. Loop interchange for better cache behavior
 * 3. Numerical stability with max subtraction
 */
void scaled_dot_product_attention_flat(float * restrict output,
                                       const float * restrict Q,
                                       const float * restrict K,
                                       const float * restrict V,
                                       int seqLength, int depth) {
    float scale = 1.0f / sqrtf((float)depth);
    
    // Allocate contiguous arrays
    float *scores = (float *)ALIGNED_ALLOC(seqLength * seqLength * sizeof(float));
    float *attn_weights = (float *)ALIGNED_ALLOC(seqLength * seqLength * sizeof(float));
    
    // Compute Q * K^T with tiling for cache efficiency
    for (int i = 0; i < seqLength; i++) {
        const float *q_row = &Q[i * depth];
        
        for (int j = 0; j < seqLength; j++) {
            const float *k_row = &K[j * depth];
            float sum = 0.0f;
            
            int k = 0;
            #ifdef __AVX2__
            __m256 vsum = _mm256_setzero_ps();
            for (; k <= depth - 8; k += 8) {
                __m256 vq = _mm256_loadu_ps(&q_row[k]);
                __m256 vk = _mm256_loadu_ps(&k_row[k]);
                vsum = _mm256_fmadd_ps(vq, vk, vsum);
            }
            __m128 vlow = _mm256_castps256_ps128(vsum);
            __m128 vhigh = _mm256_extractf128_ps(vsum, 1);
            vlow = _mm_add_ps(vlow, vhigh);
            __m128 shuf = _mm_movehdup_ps(vlow);
            __m128 sums = _mm_add_ps(vlow, shuf);
            shuf = _mm_movehl_ps(shuf, sums);
            sums = _mm_add_ss(sums, shuf);
            sum = _mm_cvtss_f32(sums);
            #endif
            
            for (; k < depth; k++) {
                sum += q_row[k] * k_row[k];
            }
            scores[i * seqLength + j] = sum * scale;
        }
    }
    
    // Softmax with numerical stability (row-wise)
    for (int i = 0; i < seqLength; i++) {
        float *score_row = &scores[i * seqLength];
        float *attn_row = &attn_weights[i * seqLength];
        
        // Find max for numerical stability
        float max_val = score_row[0];
        for (int j = 1; j < seqLength; j++) {
            if (score_row[j] > max_val) max_val = score_row[j];
        }
        
        // Compute exp and sum
        float sum_exp = 0.0f;
        for (int j = 0; j < seqLength; j++) {
            attn_row[j] = expf(score_row[j] - max_val);
            sum_exp += attn_row[j];
        }
        
        // Normalize
        float inv_sum = 1.0f / sum_exp;
        for (int j = 0; j < seqLength; j++) {
            attn_row[j] *= inv_sum;
        }
    }
    
    // Initialize output to zero
    memset(output, 0, seqLength * depth * sizeof(float));
    
    // Compute weighted sum of V with cache-friendly access pattern
    // Loop order optimized: i (output row), j (attention weight), k (depth)
    for (int i = 0; i < seqLength; i++) {
        float *out_row = &output[i * depth];
        const float *attn_row = &attn_weights[i * seqLength];
        
        for (int j = 0; j < seqLength; j++) {
            float weight = attn_row[j];
            const float *v_row = &V[j * depth];
            
            int k = 0;
            #ifdef __AVX2__
            __m256 vweight = _mm256_set1_ps(weight);
            for (; k <= depth - 8; k += 8) {
                __m256 vout = _mm256_loadu_ps(&out_row[k]);
                __m256 vv = _mm256_loadu_ps(&v_row[k]);
                vout = _mm256_fmadd_ps(vweight, vv, vout);
                _mm256_storeu_ps(&out_row[k], vout);
            }
            #endif
            
            for (; k < depth; k++) {
                out_row[k] += weight * v_row[k];
            }
        }
    }
    
    free(scores);
    free(attn_weights);
}

/*
 * CACHE-OPTIMIZED MATRIX ADDITION
 */
static inline void matrix_add_flat(float * restrict result,
                                   const float * restrict x,
                                   const float * restrict y,
                                   int size) {
    int i = 0;
    #ifdef __AVX2__
    for (; i <= size - 8; i += 8) {
        __m256 vx = _mm256_loadu_ps(&x[i]);
        __m256 vy = _mm256_loadu_ps(&y[i]);
        _mm256_storeu_ps(&result[i], _mm256_add_ps(vx, vy));
    }
    #endif
    for (; i < size; i++) {
        result[i] = x[i] + y[i];
    }
}

/*
 * CACHE-OPTIMIZED LAYER NORMALIZATION
 */
static inline void norm_flat(float * restrict output,
                             const float * restrict input,
                             int seqLength, int features) {
    for (int i = 0; i < seqLength; i++) {
        const float *in_row = &input[i * features];
        float *out_row = &output[i * features];
        
        // Compute mean (single pass through row - cache friendly)
        float sum = 0.0f;
        int j = 0;
        #ifdef __AVX2__
        __m256 vsum = _mm256_setzero_ps();
        for (; j <= features - 8; j += 8) {
            vsum = _mm256_add_ps(vsum, _mm256_loadu_ps(&in_row[j]));
        }
        __m128 vlow = _mm256_castps256_ps128(vsum);
        __m128 vhigh = _mm256_extractf128_ps(vsum, 1);
        vlow = _mm_add_ps(vlow, vhigh);
        __m128 shuf = _mm_movehdup_ps(vlow);
        __m128 sums_128 = _mm_add_ps(vlow, shuf);
        shuf = _mm_movehl_ps(shuf, sums_128);
        sums_128 = _mm_add_ss(sums_128, shuf);
        sum = _mm_cvtss_f32(sums_128);
        #endif
        for (; j < features; j++) sum += in_row[j];
        
        float mean = sum / features;
        
        // Compute variance (single pass)
        float var_sum = 0.0f;
        j = 0;
        #ifdef __AVX2__
        __m256 vmean = _mm256_set1_ps(mean);
        __m256 vvar = _mm256_setzero_ps();
        for (; j <= features - 8; j += 8) {
            __m256 vx = _mm256_loadu_ps(&in_row[j]);
            __m256 vdiff = _mm256_sub_ps(vx, vmean);
            vvar = _mm256_fmadd_ps(vdiff, vdiff, vvar);
        }
        vlow = _mm256_castps256_ps128(vvar);
        vhigh = _mm256_extractf128_ps(vvar, 1);
        vlow = _mm_add_ps(vlow, vhigh);
        shuf = _mm_movehdup_ps(vlow);
        sums_128 = _mm_add_ps(vlow, shuf);
        shuf = _mm_movehl_ps(shuf, sums_128);
        sums_128 = _mm_add_ss(sums_128, shuf);
        var_sum = _mm_cvtss_f32(sums_128);
        #endif
        for (; j < features; j++) {
            float diff = in_row[j] - mean;
            var_sum += diff * diff;
        }
        
        float inv_std = 1.0f / sqrtf(var_sum / features + EPSILON);
        
        // Normalize
        j = 0;
        #ifdef __AVX2__
        __m256 vinv_std = _mm256_set1_ps(inv_std);
        for (; j <= features - 8; j += 8) {
            __m256 vx = _mm256_loadu_ps(&in_row[j]);
            __m256 vnorm = _mm256_mul_ps(_mm256_sub_ps(vx, vmean), vinv_std);
            _mm256_storeu_ps(&out_row[j], vnorm);
        }
        #endif
        for (; j < features; j++) {
            out_row[j] = (in_row[j] - mean) * inv_std;
        }
    }
}

/*
 * CACHE-OPTIMIZED GELU ACTIVATION
 */
static inline void gelu_flat(float * restrict output, const float * restrict input, int size) {
    const float sqrt_2_pi = sqrtf(2.0f / M_PI);
    
    for (int i = 0; i < size; i++) {
        float x = input[i];
        float x3 = x * x * x;
        output[i] = 0.5f * x * (1.0f + tanhf(sqrt_2_pi * (x + 0.044715f * x3)));
    }
}

/*
 * CACHE-OPTIMIZED TRANSFORMER BLOCK
 */
float *block_flat(float *x, int seqLength, int embeddingSize, BlockWeights weights) {
    int total_size = seqLength * embeddingSize;
    int mlp_size = seqLength * MLP_HIDDEN_SIZE;
    
    // Allocate all buffers upfront (reduces allocation overhead)
    float *normalized_x = (float *)ALIGNED_ALLOC(total_size * sizeof(float));
    float *Q = (float *)ALIGNED_ALLOC(total_size * sizeof(float));
    float *K = (float *)ALIGNED_ALLOC(total_size * sizeof(float));
    float *V = (float *)ALIGNED_ALLOC(total_size * sizeof(float));
    float *attn_output = (float *)ALIGNED_ALLOC(total_size * sizeof(float));
    float *x_added = (float *)ALIGNED_ALLOC(total_size * sizeof(float));
    float *normalized_x_added = (float *)ALIGNED_ALLOC(total_size * sizeof(float));
    float *mlp_hidden = (float *)ALIGNED_ALLOC(mlp_size * sizeof(float));
    float *mlp_gelu = (float *)ALIGNED_ALLOC(mlp_size * sizeof(float));
    float *mlp_output = (float *)ALIGNED_ALLOC(total_size * sizeof(float));
    float *output = (float *)ALIGNED_ALLOC(total_size * sizeof(float));
    
    // Layer norm
    norm_flat(normalized_x, x, seqLength, embeddingSize);
    
    // Compute Q, K, V for each position
    for (int i = 0; i < seqLength; i++) {
        linear_tiled(&Q[i * embeddingSize], &normalized_x[i * embeddingSize],
                     weights.q_mlp.weights, weights.q_mlp.biases,
                     weights.q_mlp.fcInputSize, weights.q_mlp.fcOutputSize);
        linear_tiled(&K[i * embeddingSize], &normalized_x[i * embeddingSize],
                     weights.k_mlp.weights, weights.k_mlp.biases,
                     weights.k_mlp.fcInputSize, weights.k_mlp.fcOutputSize);
        linear_tiled(&V[i * embeddingSize], &normalized_x[i * embeddingSize],
                     weights.v_mlp.weights, weights.v_mlp.biases,
                     weights.v_mlp.fcInputSize, weights.v_mlp.fcOutputSize);
    }
    
    // Multi-head attention
    // Process each head separately but store results contiguously
    memset(attn_output, 0, total_size * sizeof(float));
    
    for (int h = 0; h < NUM_HEADS; h++) {
        int head_offset = h * HEAD_DIM;
        
        // Extract head slices (contiguous copy for cache efficiency)
        float *Q_head = (float *)ALIGNED_ALLOC(seqLength * HEAD_DIM * sizeof(float));
        float *K_head = (float *)ALIGNED_ALLOC(seqLength * HEAD_DIM * sizeof(float));
        float *V_head = (float *)ALIGNED_ALLOC(seqLength * HEAD_DIM * sizeof(float));
        float *head_out = (float *)ALIGNED_ALLOC(seqLength * HEAD_DIM * sizeof(float));
        
        for (int i = 0; i < seqLength; i++) {
            memcpy(&Q_head[i * HEAD_DIM], &Q[i * embeddingSize + head_offset], HEAD_DIM * sizeof(float));
            memcpy(&K_head[i * HEAD_DIM], &K[i * embeddingSize + head_offset], HEAD_DIM * sizeof(float));
            memcpy(&V_head[i * HEAD_DIM], &V[i * embeddingSize + head_offset], HEAD_DIM * sizeof(float));
        }
        
        // Attention for this head
        scaled_dot_product_attention_flat(head_out, Q_head, K_head, V_head, seqLength, HEAD_DIM);
        
        // Copy back to concatenated output
        for (int i = 0; i < seqLength; i++) {
            memcpy(&attn_output[i * embeddingSize + head_offset], &head_out[i * HEAD_DIM], HEAD_DIM * sizeof(float));
        }
        
        free(Q_head);
        free(K_head);
        free(V_head);
        free(head_out);
    }
    
    // Residual connection 1
    matrix_add_flat(x_added, x, attn_output, total_size);
    
    // Layer norm 2
    norm_flat(normalized_x_added, x_added, seqLength, embeddingSize);
    
    // MLP: Linear -> GELU -> Linear
    for (int i = 0; i < seqLength; i++) {
        linear_tiled(&mlp_hidden[i * MLP_HIDDEN_SIZE], &normalized_x_added[i * embeddingSize],
                     weights.first_block_MLP.weights, weights.first_block_MLP.biases,
                     weights.first_block_MLP.fcInputSize, weights.first_block_MLP.fcOutputSize);
    }
    
    gelu_flat(mlp_gelu, mlp_hidden, mlp_size);
    
    for (int i = 0; i < seqLength; i++) {
        linear_tiled(&mlp_output[i * embeddingSize], &mlp_gelu[i * MLP_HIDDEN_SIZE],
                     weights.second_block_MLP.weights, weights.second_block_MLP.biases,
                     weights.second_block_MLP.fcInputSize, weights.second_block_MLP.fcOutputSize);
    }
    
    // Residual connection 2
    matrix_add_flat(output, x_added, mlp_output, total_size);
    
    // Free intermediate buffers
    free(normalized_x);
    free(Q);
    free(K);
    free(V);
    free(attn_output);
    free(x_added);
    free(normalized_x_added);
    free(mlp_hidden);
    free(mlp_gelu);
    free(mlp_output);
    
    return output;
}

/*
 * MODEL FORWARD PASS
 */
float *model(int *tokens, int seqLength, GPT2Weights weights) {
    int total_size = seqLength * EMBEDDING_SIZE;
    
    // Initialize embeddings
    float *h = (float *)ALIGNED_ALLOC(total_size * sizeof(float));
    
    for (int i = 0; i < seqLength; i++) {
        int token_offset = tokens[i] * EMBEDDING_SIZE;
        int pos_offset = i * EMBEDDING_SIZE;
        float *h_row = &h[i * EMBEDDING_SIZE];
        
        // Add token and position embeddings
        int j = 0;
        #ifdef __AVX2__
        for (; j <= EMBEDDING_SIZE - 8; j += 8) {
            __m256 vwte = _mm256_loadu_ps(&weights.wte[token_offset + j]);
            __m256 vwpe = _mm256_loadu_ps(&weights.wpe[pos_offset + j]);
            _mm256_storeu_ps(&h_row[j], _mm256_add_ps(vwte, vwpe));
        }
        #endif
        for (; j < EMBEDDING_SIZE; j++) {
            h_row[j] = weights.wte[token_offset + j] + weights.wpe[pos_offset + j];
        }
    }
    
    // Pass through transformer blocks
    for (int b = 0; b < NUM_BLOCKS; b++) {
        float *new_h = block_flat(h, seqLength, EMBEDDING_SIZE, weights.blocks[b]);
        free(h);
        h = new_h;
    }
    
    // Final layer norm
    float *h_norm = (float *)ALIGNED_ALLOC(total_size * sizeof(float));
    norm_flat(h_norm, h, seqLength, EMBEDDING_SIZE);
    
    // Get logits for last token
    float *logits = (float *)ALIGNED_ALLOC(VOCAB_SIZE * sizeof(float));
    linear_tiled(logits, &h_norm[(seqLength - 1) * EMBEDDING_SIZE],
                 weights.logits_mlp.weights, weights.logits_mlp.biases,
                 weights.logits_mlp.fcInputSize, weights.logits_mlp.fcOutputSize);
    
    free(h);
    free(h_norm);
    
    return logits;
}

/*
 * WEIGHT INITIALIZATION (with contiguous memory layout)
 */
void initialize_linear_layer(LinearLayer *layer, int inputSize, int outputSize) {
    layer->fcInputSize = inputSize;
    layer->fcOutputSize = outputSize;
    
    // Allocate contiguous memory for weights (row-major order)
    layer->weights = (float *)ALIGNED_ALLOC(outputSize * inputSize * sizeof(float));
    layer->biases = (float *)ALIGNED_ALLOC(outputSize * sizeof(float));
    
    for (int i = 0; i < outputSize; i++) {
        layer->biases[i] = 0.0f;
        for (int j = 0; j < inputSize; j++) {
            layer->weights[i * inputSize + j] = ((float)rand() / RAND_MAX) * 0.02f - 0.01f;
        }
    }
}

GPT2Weights initialize_weights() {
    GPT2Weights weights;
    
    // Token embeddings (contiguous)
    weights.wte = (float *)ALIGNED_ALLOC(VOCAB_SIZE * EMBEDDING_SIZE * sizeof(float));
    for (int i = 0; i < VOCAB_SIZE * EMBEDDING_SIZE; i++) {
        weights.wte[i] = ((float)rand() / RAND_MAX) * 0.02f - 0.01f;
    }
    
    // Position embeddings (contiguous)
    weights.wpe = (float *)ALIGNED_ALLOC(MAX_POSITION_EMBEDDINGS * EMBEDDING_SIZE * sizeof(float));
    for (int i = 0; i < MAX_POSITION_EMBEDDINGS * EMBEDDING_SIZE; i++) {
        weights.wpe[i] = ((float)rand() / RAND_MAX) * 0.02f - 0.01f;
    }
    
    // Transformer blocks
    weights.blocks = (BlockWeights *)malloc(NUM_BLOCKS * sizeof(BlockWeights));
    for (int b = 0; b < NUM_BLOCKS; b++) {
        initialize_linear_layer(&weights.blocks[b].q_mlp, EMBEDDING_SIZE, EMBEDDING_SIZE);
        initialize_linear_layer(&weights.blocks[b].k_mlp, EMBEDDING_SIZE, EMBEDDING_SIZE);
        initialize_linear_layer(&weights.blocks[b].v_mlp, EMBEDDING_SIZE, EMBEDDING_SIZE);
        initialize_linear_layer(&weights.blocks[b].first_block_MLP, EMBEDDING_SIZE, MLP_HIDDEN_SIZE);
        initialize_linear_layer(&weights.blocks[b].second_block_MLP, MLP_HIDDEN_SIZE, EMBEDDING_SIZE);
    }
    
    // Logits layer
    initialize_linear_layer(&weights.logits_mlp, EMBEDDING_SIZE, VOCAB_SIZE);
    
    printf("GPT-2 Weights initialization complete.\n");
    return weights;
}

void free_linear_layer(LinearLayer *layer) {
    free(layer->weights);
    free(layer->biases);
}

void free_weights(GPT2Weights *weights) {
    free(weights->wte);
    free(weights->wpe);
    
    for (int b = 0; b < NUM_BLOCKS; b++) {
        free_linear_layer(&weights->blocks[b].q_mlp);
        free_linear_layer(&weights->blocks[b].k_mlp);
        free_linear_layer(&weights->blocks[b].v_mlp);
        free_linear_layer(&weights->blocks[b].first_block_MLP);
        free_linear_layer(&weights->blocks[b].second_block_MLP);
    }
    free(weights->blocks);
    free_linear_layer(&weights->logits_mlp);
}

int main() {
    srand(42);
    
    int seqLength = 5;
    int tokens[] = {10, 20, 30, 40, 50};
    
    GPT2Weights weights = initialize_weights();
    float *logits = model(tokens, seqLength, weights);
    
    // Find max logit
    int max_index = 0;
    float max_value = logits[0];
    for (int i = 1; i < VOCAB_SIZE; i++) {
        if (logits[i] > max_value) {
            max_value = logits[i];
            max_index = i;
        }
    }
    
    printf("Predicted next token ID: %d\n", max_index);
    
    free(logits);
    free_weights(&weights);
    return 0;
}
