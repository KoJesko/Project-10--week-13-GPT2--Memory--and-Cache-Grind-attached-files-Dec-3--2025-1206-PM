#!/bin/bash
# Profiling and benchmarking script for GPT-2 implementation
# ECE 5755 Modern Computer Systems and Architecture - Lab 5

echo "=========================================="
echo "GPT-2 Performance Profiling and Benchmarking"
echo "=========================================="
echo ""

cd "$(dirname "$0")"

# Compile baseline
echo "Compiling baseline (gcc without optimization)..."
gcc gpt2.c -o gpt2_baseline -lm

# Compile optimized
echo "Compiling optimized (AVX2 + O2 + fast-math)..."
gcc -mavx2 -mfma -O2 -ffast-math gpt2_optimized.c -o gpt2_optimized -lm

echo ""
echo "=========================================="
echo "CORRECTNESS CHECK"
echo "=========================================="
echo ""

echo "Baseline output:"
./gpt2_baseline

echo ""
echo "Optimized output:"
./gpt2_optimized

echo ""
echo "=========================================="
echo "PERFORMANCE BENCHMARKING"
echo "=========================================="
echo ""

echo "Running baseline 5 times..."
baseline_total=0
for i in 1 2 3 4 5; do
    result=$( { time ./gpt2_baseline > /dev/null; } 2>&1 | grep real | awk '{print $2}')
    echo "  Run $i: $result"
done

echo ""
echo "Running optimized 5 times..."
for i in 1 2 3 4 5; do
    result=$( { time ./gpt2_optimized > /dev/null; } 2>&1 | grep real | awk '{print $2}')
    echo "  Run $i: $result"
done

echo ""
echo "=========================================="
echo "GPROF PROFILING - BASELINE"
echo "=========================================="
echo ""

gcc -pg gpt2.c -o gpt2_profile_baseline -lm
./gpt2_profile_baseline > /dev/null
echo "Function-level breakdown (baseline):"
gprof gpt2_profile_baseline gmon.out 2>/dev/null | head -20

echo ""
echo "=========================================="
echo "GPROF PROFILING - OPTIMIZED"
echo "=========================================="
echo ""

gcc -pg -mavx2 -mfma -O2 -ffast-math gpt2_optimized.c -o gpt2_profile_optimized -lm
./gpt2_profile_optimized > /dev/null
echo "Function-level breakdown (optimized):"
gprof gpt2_profile_optimized gmon.out 2>/dev/null | head -20

echo ""
echo "=========================================="
echo "SUMMARY"
echo "=========================================="
echo ""
echo "Optimization techniques applied:"
echo "  1. AVX2 SIMD vectorization for matrix operations"
echo "  2. Loop unrolling via compiler optimization (-O2)"
echo "  3. Fast math optimizations (-ffast-math)"
echo "  4. FMA (Fused Multiply-Add) instructions"
echo "  5. Reduced memory allocations (reusing buffers)"
echo "  6. Inline function hints for hot paths"
echo "  7. Numerical stability improvements in softmax"
echo ""
echo "Cleanup..."
rm -f gpt2_profile_baseline gpt2_profile_optimized gmon.out
echo "Done!"
