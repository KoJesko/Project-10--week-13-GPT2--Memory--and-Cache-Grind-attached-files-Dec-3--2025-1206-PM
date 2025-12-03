#define _USE_MATH_DEFINES
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <immintrin.h>  // For SIMD intrinsics (AVX2)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifndef INFINITY
#define INFINITY (1.0f/0.0f)
#endif

#define EPSILON 1e-5f
#define EMBEDDING_SIZE 768   // GPT-2 base model embedding size
#define NUM_BLOCKS 12        // Number of transformer blocks in GPT-2 base model
#define NUM_HEADS 12         // Number of attention heads
#define HEAD_DIM (EMBEDDING_SIZE / NUM_HEADS) // Dimension of each attention head
#define VOCAB_SIZE 50257     // GPT-2 vocabulary size
#define MAX_POSITION_EMBEDDINGS 1024 // Maximum sequence length
#define MLP_HIDDEN_SIZE (EMBEDDING_SIZE * 4)  // 3072

// Force inline for frequently called functions
#define FORCE_INLINE __attribute__((always_inline)) inline

// Define the necessary data structures
typedef struct {
    float **weights; // weights[fcOutputSize][fcInputSize]
    float *biases;   // biases[fcOutputSize]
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
    float **wpe;         // Positional embeddings
    float **wte;         // Token embeddings
    BlockWeights *blocks;
    LinearLayer logits_mlp;
} GPT2Weights;

// ============================================================================
// OPTIMIZED LINEAR LAYER - AVX2 SIMD vectorization
// ============================================================================
FORCE_INLINE void linear_into(float *output, float *fcInput, float **weights, float *biases, int fcInputSize, int fcOutputSize) {
    // Copy biases first
    memcpy(output, biases, fcOutputSize * sizeof(float));
    
    // Use SIMD for dot product
    for (int i = 0; i < fcOutputSize; i++) {
        float sum = 0.0f;
        int j = 0;
        
        #ifdef __AVX2__
        __m256 vsum = _mm256_setzero_ps();
        for (; j <= fcInputSize - 8; j += 8) {
            __m256 vinput = _mm256_loadu_ps(&fcInput[j]);
            __m256 vweight = _mm256_loadu_ps(&weights[i][j]);
            vsum = _mm256_fmadd_ps(vinput, vweight, vsum);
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
        
        // Handle remaining elements
        for (; j < fcInputSize; j++) {
            sum += fcInput[j] * weights[i][j];
        }
        output[i] += sum;
    }
}

// Original linear that allocates memory (for compatibility)
float *linear(float *fcInput, float **weights, float *biases, int fcInputSize, int fcOutputSize) {
    float *output = (float *)malloc(fcOutputSize * sizeof(float));
    linear_into(output, fcInput, weights, biases, fcInputSize, fcOutputSize);
    return output;
}

// ============================================================================
// OPTIMIZED SCALED DOT-PRODUCT ATTENTION
// ============================================================================
float **scaled_dot_product_attention(float **Q, float **K, float **V, int seqLength, int depth) {
    float scale = 1.0f / sqrtf((float)depth);
    
    // Allocate scores
    float **scores = (float **)malloc(seqLength * sizeof(float *));
    float **attention_weights = (float **)malloc(seqLength * sizeof(float *));
    float **output = (float **)malloc(seqLength * sizeof(float *));
    
    for (int i = 0; i < seqLength; i++) {
        scores[i] = (float *)malloc(seqLength * sizeof(float));
        attention_weights[i] = (float *)malloc(seqLength * sizeof(float));
        output[i] = (float *)calloc(depth, sizeof(float));
    }
    
    // Compute Q * K^T with SIMD
    for (int i = 0; i < seqLength; i++) {
        for (int j = 0; j < seqLength; j++) {
            float sum = 0.0f;
            int k = 0;
            
            #ifdef __AVX2__
            __m256 vsum = _mm256_setzero_ps();
            for (; k <= depth - 8; k += 8) {
                __m256 vq = _mm256_loadu_ps(&Q[i][k]);
                __m256 vk = _mm256_loadu_ps(&K[j][k]);
                vsum = _mm256_fmadd_ps(vq, vk, vsum);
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
            
            for (; k < depth; k++) {
                sum += Q[i][k] * K[j][k];
            }
            scores[i][j] = sum * scale;
        }
    }

    // Apply softmax with numerical stability (subtract max for overflow prevention)
    for (int i = 0; i < seqLength; i++) {
        // Find max for numerical stability
        float max_score = scores[i][0];
        for (int j = 1; j < seqLength; j++) {
            if (scores[i][j] > max_score) max_score = scores[i][j];
        }
        
        float sum_exp = 0.0f;
        for (int j = 0; j < seqLength; j++) {
            attention_weights[i][j] = expf(scores[i][j] - max_score);
            sum_exp += attention_weights[i][j];
        }
        
        float inv_sum = 1.0f / sum_exp;
        for (int j = 0; j < seqLength; j++) {
            attention_weights[i][j] *= inv_sum;
        }
    }

    // Compute attention output with SIMD
    for (int i = 0; i < seqLength; i++) {
        for (int j = 0; j < seqLength; j++) {
            float weight = attention_weights[i][j];
            int k = 0;
            
            #ifdef __AVX2__
            __m256 vweight = _mm256_set1_ps(weight);
            for (; k <= depth - 8; k += 8) {
                __m256 vout = _mm256_loadu_ps(&output[i][k]);
                __m256 vv = _mm256_loadu_ps(&V[j][k]);
                vout = _mm256_fmadd_ps(vweight, vv, vout);
                _mm256_storeu_ps(&output[i][k], vout);
            }
            #endif
            
            for (; k < depth; k++) {
                output[i][k] += weight * V[j][k];
            }
        }
    }

    // Free intermediate allocations
    for (int i = 0; i < seqLength; i++) {
        free(scores[i]);
        free(attention_weights[i]);
    }
    free(scores);
    free(attention_weights);

    return output;
}

// ============================================================================
// OPTIMIZED MATRIX ADDITION - SIMD
// ============================================================================
FORCE_INLINE void matrix_add_into(float **result, float **x, float **y, int numRow, int numCol) {
    for (int i = 0; i < numRow; i++) {
        int j = 0;
        #ifdef __AVX2__
        for (; j <= numCol - 8; j += 8) {
            __m256 vx = _mm256_loadu_ps(&x[i][j]);
            __m256 vy = _mm256_loadu_ps(&y[i][j]);
            __m256 vsum = _mm256_add_ps(vx, vy);
            _mm256_storeu_ps(&result[i][j], vsum);
        }
        #endif
        for (; j < numCol; j++) {
            result[i][j] = x[i][j] + y[i][j];
        }
    }
}

float **matrix_add(float **x, float **y, int numRow, int numCol) {
    float **result = (float **)malloc(numRow * sizeof(float *));
    for (int i = 0; i < numRow; i++) {
        result[i] = (float *)malloc(numCol * sizeof(float));
    }
    matrix_add_into(result, x, y, numRow, numCol);
    return result;
}

// ============================================================================
// OPTIMIZED LAYER NORMALIZATION - SIMD
// ============================================================================
FORCE_INLINE void norm_into(float **normalized, float **x, int seqLength, int features) {
    for (int i = 0; i < seqLength; i++) {
        // Compute mean with SIMD
        float mean = 0.0f;
        int j = 0;
        
        #ifdef __AVX2__
        __m256 vsum = _mm256_setzero_ps();
        for (; j <= features - 8; j += 8) {
            __m256 vx = _mm256_loadu_ps(&x[i][j]);
            vsum = _mm256_add_ps(vsum, vx);
        }
        // Horizontal sum
        __m128 vlow = _mm256_castps256_ps128(vsum);
        __m128 vhigh = _mm256_extractf128_ps(vsum, 1);
        vlow = _mm_add_ps(vlow, vhigh);
        __m128 shuf = _mm_movehdup_ps(vlow);
        __m128 sums = _mm_add_ps(vlow, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        mean = _mm_cvtss_f32(sums);
        #endif
        
        for (; j < features; j++) {
            mean += x[i][j];
        }
        mean /= features;

        // Compute variance with SIMD
        float variance = 0.0f;
        j = 0;
        
        #ifdef __AVX2__
        __m256 vmean = _mm256_set1_ps(mean);
        __m256 vvar = _mm256_setzero_ps();
        for (; j <= features - 8; j += 8) {
            __m256 vx = _mm256_loadu_ps(&x[i][j]);
            __m256 vdiff = _mm256_sub_ps(vx, vmean);
            vvar = _mm256_fmadd_ps(vdiff, vdiff, vvar);
        }
        // Horizontal sum
        vlow = _mm256_castps256_ps128(vvar);
        vhigh = _mm256_extractf128_ps(vvar, 1);
        vlow = _mm_add_ps(vlow, vhigh);
        shuf = _mm_movehdup_ps(vlow);
        sums = _mm_add_ps(vlow, shuf);
        shuf = _mm_movehl_ps(shuf, sums);
        sums = _mm_add_ss(sums, shuf);
        variance = _mm_cvtss_f32(sums);
        #endif
        
        for (; j < features; j++) {
            float diff = x[i][j] - mean;
            variance += diff * diff;
        }
        variance /= features;

        // Normalize with SIMD
        float inv_std = 1.0f / sqrtf(variance + EPSILON);
        j = 0;
        
        #ifdef __AVX2__
        __m256 vinv_std = _mm256_set1_ps(inv_std);
        for (; j <= features - 8; j += 8) {
            __m256 vx = _mm256_loadu_ps(&x[i][j]);
            __m256 vdiff = _mm256_sub_ps(vx, vmean);
            __m256 vnorm = _mm256_mul_ps(vdiff, vinv_std);
            _mm256_storeu_ps(&normalized[i][j], vnorm);
        }
        #endif
        
        for (; j < features; j++) {
            normalized[i][j] = (x[i][j] - mean) * inv_std;
        }
    }
}

float **norm(float **x, int seqLength, int features) {
    float **normalized = (float **)malloc(seqLength * sizeof(float *));
    for (int i = 0; i < seqLength; i++) {
        normalized[i] = (float *)malloc(features * sizeof(float));
    }
    norm_into(normalized, x, seqLength, features);
    return normalized;
}

// ============================================================================
// OPTIMIZED GELU ACTIVATION - Fast approximation with SIMD
// ============================================================================
FORCE_INLINE void gelu_into(float *output, float *x, int size) {
    const float sqrt_2_over_pi = sqrtf(2.0f / M_PI);
    int i = 0;
    
    #ifdef __AVX2__
    __m256 v_sqrt_2_over_pi = _mm256_set1_ps(sqrt_2_over_pi);
    __m256 v_half = _mm256_set1_ps(0.5f);
    __m256 v_one = _mm256_set1_ps(1.0f);
    __m256 v_coeff = _mm256_set1_ps(0.044715f);
    
    for (; i <= size - 8; i += 8) {
        __m256 vx = _mm256_loadu_ps(&x[i]);
        __m256 vx3 = _mm256_mul_ps(_mm256_mul_ps(vx, vx), vx);
        __m256 vinner = _mm256_fmadd_ps(v_coeff, vx3, vx);
        vinner = _mm256_mul_ps(v_sqrt_2_over_pi, vinner);
        
        // Approximate tanh using a polynomial or use actual tanh
        // For accuracy, we'll compute tanh element-wise for remaining
        float temp[8];
        _mm256_storeu_ps(temp, vinner);
        for (int k = 0; k < 8; k++) {
            temp[k] = tanhf(temp[k]);
        }
        __m256 vtanh = _mm256_loadu_ps(temp);
        
        __m256 vgelu = _mm256_mul_ps(v_half, vx);
        vgelu = _mm256_mul_ps(vgelu, _mm256_add_ps(v_one, vtanh));
        _mm256_storeu_ps(&output[i], vgelu);
    }
    #endif
    
    for (; i < size; i++) {
        output[i] = 0.5f * x[i] * (1.0f + tanhf(sqrt_2_over_pi * (x[i] + 0.044715f * x[i] * x[i] * x[i])));
    }
}

float *gelu(float *x, int size) {
    float *output = (float *)malloc(size * sizeof(float));
    gelu_into(output, x, size);
    return output;
}

// Function to compute positions
int *positions_for(int *tokens, int seqLength, int past_length) {
    int *positions = (int *)malloc(seqLength * sizeof(int));
    for (int i = 0; i < seqLength; i++) {
        positions[i] = past_length + i;
    }
    return positions;
}

// ============================================================================
// OPTIMIZED TRANSFORMER BLOCK
// ============================================================================
float **block(float **x, int seqLength, int embeddingSize, BlockWeights weights) {
    // Extract weights
    LinearLayer q_mlp = weights.q_mlp;
    LinearLayer k_mlp = weights.k_mlp;
    LinearLayer v_mlp = weights.v_mlp;
    LinearLayer first_block_MLP = weights.first_block_MLP;
    LinearLayer second_block_MLP = weights.second_block_MLP;

    // Apply layer normalization to x
    float **normalized_x = norm(x, seqLength, embeddingSize);

    // Allocate memory for Q, K, V
    float **Q = (float **)malloc(seqLength * sizeof(float *));
    float **K = (float **)malloc(seqLength * sizeof(float *));
    float **V = (float **)malloc(seqLength * sizeof(float *));
    for (int i = 0; i < seqLength; i++) {
        Q[i] = linear(normalized_x[i], q_mlp.weights, q_mlp.biases, q_mlp.fcInputSize, q_mlp.fcOutputSize);
        K[i] = linear(normalized_x[i], k_mlp.weights, k_mlp.biases, k_mlp.fcInputSize, k_mlp.fcOutputSize);
        V[i] = linear(normalized_x[i], v_mlp.weights, v_mlp.biases, v_mlp.fcInputSize, v_mlp.fcOutputSize);
    }

    // Reshape Q, K, V for multi-head attention
    float ***Q_heads = (float ***)malloc(NUM_HEADS * sizeof(float **));
    float ***K_heads = (float ***)malloc(NUM_HEADS * sizeof(float **));
    float ***V_heads = (float ***)malloc(NUM_HEADS * sizeof(float **));
    for (int h = 0; h < NUM_HEADS; h++) {
        Q_heads[h] = (float **)malloc(seqLength * sizeof(float *));
        K_heads[h] = (float **)malloc(seqLength * sizeof(float *));
        V_heads[h] = (float **)malloc(seqLength * sizeof(float *));
        for (int i = 0; i < seqLength; i++) {
            Q_heads[h][i] = (float *)malloc(HEAD_DIM * sizeof(float));
            K_heads[h][i] = (float *)malloc(HEAD_DIM * sizeof(float));
            V_heads[h][i] = (float *)malloc(HEAD_DIM * sizeof(float));
            memcpy(Q_heads[h][i], &Q[i][h * HEAD_DIM], HEAD_DIM * sizeof(float));
            memcpy(K_heads[h][i], &K[i][h * HEAD_DIM], HEAD_DIM * sizeof(float));
            memcpy(V_heads[h][i], &V[i][h * HEAD_DIM], HEAD_DIM * sizeof(float));
        }
    }

    // Apply attention on each head
    float ***head_outputs = (float ***)malloc(NUM_HEADS * sizeof(float **));
    for (int h = 0; h < NUM_HEADS; h++) {
        head_outputs[h] = scaled_dot_product_attention(Q_heads[h], K_heads[h], V_heads[h], seqLength, HEAD_DIM);
    }

    // Concatenate the outputs from all heads
    float **a = (float **)malloc(seqLength * sizeof(float *));
    for (int i = 0; i < seqLength; i++) {
        a[i] = (float *)malloc(embeddingSize * sizeof(float));
        for (int h = 0; h < NUM_HEADS; h++) {
            memcpy(&a[i][h * HEAD_DIM], head_outputs[h][i], HEAD_DIM * sizeof(float));
        }
    }

    // Add residual connection
    float **x_added = matrix_add(x, a, seqLength, embeddingSize);

    // Apply layer normalization
    float **normalized_x_added = norm(x_added, seqLength, embeddingSize);

    // Allocate memory for MLP output
    float **m = (float **)malloc(seqLength * sizeof(float *));
    
    // Pre-allocate buffers for MLP computation
    float *first_output = (float *)malloc(first_block_MLP.fcOutputSize * sizeof(float));
    float *gelu_output = (float *)malloc(first_block_MLP.fcOutputSize * sizeof(float));

    for (int i = 0; i < seqLength; i++) {
        linear_into(first_output, normalized_x_added[i], first_block_MLP.weights, first_block_MLP.biases, 
                    first_block_MLP.fcInputSize, first_block_MLP.fcOutputSize);
        gelu_into(gelu_output, first_output, first_block_MLP.fcOutputSize);
        m[i] = linear(gelu_output, second_block_MLP.weights, second_block_MLP.biases, 
                      second_block_MLP.fcInputSize, second_block_MLP.fcOutputSize);
    }
    
    free(first_output);
    free(gelu_output);

    // Add residual connection
    float **output = matrix_add(x_added, m, seqLength, embeddingSize);

    // Free allocated memory
    for (int i = 0; i < seqLength; i++) {
        free(normalized_x[i]);
        free(Q[i]);
        free(K[i]);
        free(V[i]);
        free(normalized_x_added[i]);
        free(m[i]);
        free(x_added[i]);
        free(a[i]);
    }
    free(normalized_x);
    free(Q);
    free(K);
    free(V);
    free(normalized_x_added);
    free(m);
    free(x_added);
    free(a);

    // Free memory for heads
    for (int h = 0; h < NUM_HEADS; h++) {
        for (int i = 0; i < seqLength; i++) {
            free(Q_heads[h][i]);
            free(K_heads[h][i]);
            free(V_heads[h][i]);
            free(head_outputs[h][i]);
        }
        free(Q_heads[h]);
        free(K_heads[h]);
        free(V_heads[h]);
        free(head_outputs[h]);
    }
    free(Q_heads);
    free(K_heads);
    free(V_heads);
    free(head_outputs);

    return output;
}

// Implement the model function
float *model(int *tokens, int seqLength, GPT2Weights weights) {
    // Compute positions
    int past_length = 0;
    int *positions = positions_for(tokens, seqLength, past_length);

    // Initialize h with embeddings
    float **h = (float **)malloc(seqLength * sizeof(float *));
    for (int i = 0; i < seqLength; i++) {
        h[i] = (float *)malloc(EMBEDDING_SIZE * sizeof(float));
        // Get word embeddings and add positional embeddings with SIMD
        int j = 0;
        #ifdef __AVX2__
        for (; j <= EMBEDDING_SIZE - 8; j += 8) {
            __m256 vwte = _mm256_loadu_ps(&weights.wte[tokens[i]][j]);
            __m256 vwpe = _mm256_loadu_ps(&weights.wpe[positions[i]][j]);
            __m256 vsum = _mm256_add_ps(vwte, vwpe);
            _mm256_storeu_ps(&h[i][j], vsum);
        }
        #endif
        for (; j < EMBEDDING_SIZE; j++) {
            h[i][j] = weights.wte[tokens[i]][j] + weights.wpe[positions[i]][j];
        }
    }

    free(positions);

    // Pass through transformer blocks
    for (int i = 0; i < NUM_BLOCKS; i++) {
        float **new_h = block(h, seqLength, EMBEDDING_SIZE, weights.blocks[i]);
        for (int j = 0; j < seqLength; j++) {
            free(h[j]);
        }
        free(h);
        h = new_h;
    }

    // Get logits for the last token
    LinearLayer logits_mlp = weights.logits_mlp;
    float *logits = linear(h[seqLength - 1], logits_mlp.weights, logits_mlp.biases, logits_mlp.fcInputSize, logits_mlp.fcOutputSize);

    // Free h
    for (int i = 0; i < seqLength; i++) {
        free(h[i]);
    }
    free(h);

    return logits;
}

void initialize_linear_layer(LinearLayer *layer, int inputSize, int outputSize) {
    layer->fcInputSize = inputSize;
    layer->fcOutputSize = outputSize;
    layer->weights = (float **)malloc(outputSize * sizeof(float *));
    layer->biases = (float *)malloc(outputSize * sizeof(float));
    for (int i = 0; i < outputSize; i++) {
        layer->weights[i] = (float *)malloc(inputSize * sizeof(float));
        layer->biases[i] = 0.0f;
        for (int j = 0; j < inputSize; j++) {
            layer->weights[i][j] = ((float)rand() / RAND_MAX) * 0.02f - 0.01f;
        }
    }
}

GPT2Weights initialize_weights() {
    GPT2Weights weights;

    // Initialize token embeddings (wte)
    weights.wte = (float **)malloc(VOCAB_SIZE * sizeof(float *));
    for (int i = 0; i < VOCAB_SIZE; i++) {
        weights.wte[i] = (float *)malloc(EMBEDDING_SIZE * sizeof(float));
        for (int j = 0; j < EMBEDDING_SIZE; j++) {
            weights.wte[i][j] = ((float)rand() / RAND_MAX) * 0.02f - 0.01f;
        }
    }

    // Initialize positional embeddings (wpe)
    weights.wpe = (float **)malloc(MAX_POSITION_EMBEDDINGS * sizeof(float *));
    for (int i = 0; i < MAX_POSITION_EMBEDDINGS; i++) {
        weights.wpe[i] = (float *)malloc(EMBEDDING_SIZE * sizeof(float));
        for (int j = 0; j < EMBEDDING_SIZE; j++) {
            weights.wpe[i][j] = ((float)rand() / RAND_MAX) * 0.02f - 0.01f;
        }
    }

    weights.blocks = (BlockWeights *)malloc(NUM_BLOCKS * sizeof(BlockWeights));
    for (int b = 0; b < NUM_BLOCKS; b++) {
        initialize_linear_layer(&weights.blocks[b].q_mlp, EMBEDDING_SIZE, EMBEDDING_SIZE);
        initialize_linear_layer(&weights.blocks[b].k_mlp, EMBEDDING_SIZE, EMBEDDING_SIZE);
        initialize_linear_layer(&weights.blocks[b].v_mlp, EMBEDDING_SIZE, EMBEDDING_SIZE);

        int mlpHiddenSize = EMBEDDING_SIZE * 4;
        initialize_linear_layer(&weights.blocks[b].first_block_MLP, EMBEDDING_SIZE, mlpHiddenSize);
        initialize_linear_layer(&weights.blocks[b].second_block_MLP, mlpHiddenSize, EMBEDDING_SIZE);
    }

    initialize_linear_layer(&weights.logits_mlp, EMBEDDING_SIZE, VOCAB_SIZE);

    printf("GPT-2 Weights initialization complete.\n");
    return weights;
}

void free_linear_layer(LinearLayer *layer) {
    for (int i = 0; i < layer->fcOutputSize; i++) {
        free(layer->weights[i]);
    }
    free(layer->weights);
    free(layer->biases);
}

void free_weights(GPT2Weights *weights) {
    for (int i = 0; i < VOCAB_SIZE; i++) {
        free(weights->wte[i]);
    }
    free(weights->wte);

    for (int i = 0; i < MAX_POSITION_EMBEDDINGS; i++) {
        free(weights->wpe[i]);
    }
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

// Test case
int main() {
    srand(42);

    int seqLength = 5;
    int tokens[] = { 10, 20, 30, 40, 50 };

    GPT2Weights weights = initialize_weights();
    float *logits = model(tokens, seqLength, weights);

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
