import os
import json
import numpy as np
from scipy import stats

def investigate_overview_trace():
    print("\n--- [1] Overview Trace Investigation ---")
    path = "data/overview_trace.npy"
    if not os.path.exists(path):
        print("overview_trace.npy not found.")
        return {}
    
    overview = np.load(path, mmap_mode="r")
    stat_info = os.stat(path)
    res = {
        "path": path,
        "shape": list(overview.shape),
        "dtype": str(overview.dtype),
        "ndim": overview.ndim,
        "file_size_bytes": stat_info.st_size,
        "min": float(np.min(overview)),
        "max": float(np.max(overview)),
        "mean": float(np.mean(overview)),
        "std": float(np.std(overview)),
    }
    print(f"Overview shape: {res['shape']}, dtype: {res['dtype']}, size: {res['file_size_bytes']} bytes")
    print(f"Min: {res['min']:.6f}, Max: {res['max']:.6f}, Mean: {res['mean']:.6f}, Std: {res['std']:.6f}")
    return res

def investigate_plaintexts():
    print("\n--- [2] Plaintext Investigation ---")
    path = "data/plaintext_new.txt"
    with open(path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    
    total_lines = len(lines)
    unique_lines = len(set(lines))
    line_lengths = set(len(line) for line in lines)
    
    print(f"Total plaintext lines: {total_lines}")
    print(f"Unique lines: {unique_lines}")
    print(f"Character lengths: {line_lengths}")
    
    # Parse hex bytes
    parsed = []
    for i, line in enumerate(lines):
        try:
            b = bytes.fromhex(line)
            if len(b) != 16:
                raise ValueError(f"Line {i} has length {len(b)} != 16")
            parsed.append(list(b))
        except Exception as e:
            print(f"Error parsing line {i}: {e}")
            break
            
    P = np.array(parsed, dtype=np.uint8)
    print(f"Parsed array shape: {P.shape}, dtype: {P.dtype}")
    
    # Analyze byte-wise distribution and entropy
    byte_stats = []
    for col in range(16):
        col_data = P[:, col]
        counts = np.bincount(col_data, minlength=256)
        probs = counts / float(total_lines)
        probs = probs[probs > 0]
        shannon_entropy = float(-np.sum(probs * np.log2(probs)))
        unique_vals = int(np.count_nonzero(counts))
        b_mean = float(np.mean(col_data))
        b_std = float(np.std(col_data))
        byte_stats.append({
            "byte_index": col,
            "entropy": shannon_entropy,
            "unique_values": unique_vals,
            "mean": b_mean,
            "std": b_std
        })
        print(f"Byte {col:2d}: unique={unique_vals:3d}/256, entropy={shannon_entropy:.4f} bits (max 8.0), mean={b_mean:6.2f}, std={b_std:5.2f}")
    
    # Check for consecutive increments (e.g. CTR mode counter check)
    diffs = np.diff(P, axis=0)
    is_counter = np.all(diffs[:, -1] == 1) if diffs.shape[0] > 0 else False
    print(f"Is last byte sequential counter (+1 each time)? {is_counter}")
    
    return {
        "total_lines": total_lines,
        "unique_lines": unique_lines,
        "byte_length": 16,
        "byte_stats": byte_stats,
        "is_counter": bool(is_counter)
    }

def investigate_traces():
    print("\n--- [3] Measured Traces Dataset Investigation ---")
    path = "data/trace_set_10k.npy"
    traces = np.load(path, mmap_mode="r")
    stat_info = os.stat(path)
    
    num_traces, num_samples = traces.shape
    dtype_str = str(traces.dtype)
    print(f"Dataset shape: {num_traces} traces x {num_samples} samples")
    print(f"Data type: {dtype_str}, file size: {stat_info.st_size / (1024**3):.3f} GB")
    
    # Check header / memory format
    # Sample a subset of traces across dataset
    sample_indices = [0, 100, 1000, 5000, 9999]
    sample_traces = np.array([traces[idx] for idx in sample_indices], dtype=np.float64)
    
    # Check min/max across chunks
    chunk_size = 1000
    global_min = float("inf")
    global_max = float("-inf")
    chunk_means = []
    chunk_stds = []
    
    print("\nComputing chunk-wise summary statistics...")
    for i in range(0, num_traces, chunk_size):
        chunk = np.array(traces[i:i+chunk_size], dtype=np.float64)
        c_min = float(np.min(chunk))
        c_max = float(np.max(chunk))
        global_min = min(global_min, c_min)
        global_max = max(global_max, c_max)
        chunk_means.append(float(np.mean(chunk)))
        chunk_stds.append(float(np.std(chunk)))
        
    print(f"Global trace amplitude: min={global_min:.6f}, max={global_max:.6f}")
    print(f"Mean amplitude across chunks: {np.mean(chunk_means):.6f}")
    print(f"Average trace standard deviation: {np.mean(chunk_stds):.6f}")
    
    # Alignment check via cross-correlation on a distinct window
    print("\nPerforming trace alignment assessment...")
    ref_trace = np.array(traces[0, 2000:3000], dtype=np.float64)
    ref_trace -= np.mean(ref_trace)
    ref_norm = np.linalg.norm(ref_trace)
    
    test_indices = [1, 5, 10, 50, 100, 500, 1000, 5000, 8000, 9999]
    max_lags = []
    peak_corrs = []
    
    for idx in test_indices:
        t = np.array(traces[idx, 1950:3050], dtype=np.float64)
        t -= np.mean(t)
        # Cross-correlation with ref_trace
        corr = np.correlate(t, ref_trace, mode="valid")
        lag = np.argmax(corr) - 50  # window offset is 50
        max_corr = np.max(corr) / (ref_norm * np.linalg.norm(t[np.argmax(corr):np.argmax(corr)+1000]) + 1e-12)
        max_lags.append(int(lag))
        peak_corrs.append(float(max_corr))
        
    print(f"Tested trace indices: {test_indices}")
    print(f"Detected alignment lags relative to trace 0: {max_lags}")
    print(f"Peak cross-correlations: {[round(c, 4) for c in peak_corrs]}")
    all_zero_lags = all(l == 0 for l in max_lags)
    print(f"Strict trigger synchronization / pre-aligned traces: {all_zero_lags}")
    
    return {
        "num_traces": num_traces,
        "num_samples": num_samples,
        "dtype": dtype_str,
        "file_size_gb": stat_info.st_size / (1024**3),
        "global_min": global_min,
        "global_max": global_max,
        "mean_amplitude": float(np.mean(chunk_means)),
        "std_amplitude": float(np.mean(chunk_stds)),
        "alignment_lags": max_lags,
        "strictly_aligned": all_zero_lags
    }

def main():
    print("=" * 60)
    print("PHASE 1: DATASET AND IMPLEMENTATION INVESTIGATION")
    print("=" * 60)
    
    overview_info = investigate_overview_trace()
    plaintext_info = investigate_plaintexts()
    trace_info = investigate_traces()
    
    report_data = {
        "overview": overview_info,
        "plaintext": plaintext_info,
        "traces": trace_info
    }
    
    with open("results/phase1_investigation_summary.json", "w") as f:
        json.dump(report_data, f, indent=2)
        
    print("\nPhase 1 investigation execution finished successfully.")
    print("Summary saved to results/phase1_investigation_summary.json")

if __name__ == "__main__":
    main()

