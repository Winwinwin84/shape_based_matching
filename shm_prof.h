#ifndef SHM_PROF_H
#define SHM_PROF_H
/*
 * shm_prof.h — compile-time-gated phase profiler (define SHM_PROFILE to enable).
 *
 * The default library build compiles every PROF() to nothing, so the shipped
 * shm.dll is bit-identical with and without this header present. Only the
 * shm_prof diagnostic executable defines SHM_PROFILE; it dumps the accumulated
 * per-phase times at the end of a run via shm_profile_dump() (shm_api.cpp).
 *
 * Timers measure wall time of their scope on the calling thread. Timers placed
 * inside parallel regions accumulate CPU time across worker threads and can
 * therefore exceed the wall time of the phase that contains them; the phase
 * timers around the parallel_for_items() calls are the wall-time truth.
 */
#ifndef SHM_PROFILE

#define PROF(obj, name)
#define PROF_COUNT(name)
#define PROF_ADD(name, v)
#define PROF_DUMP(phase, x, y, tid, score)

#else
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace shmprof
{
struct A
{
    std::atomic<long long> v{0};
    void add(long long n) { v.fetch_add(n, std::memory_order_relaxed); }
    long long get() const { return v.load(std::memory_order_relaxed); }
    void clear() { v.store(0, std::memory_order_relaxed); }
};

// match() phases (line2Dup.cpp)
inline A pyrdown, grad, quant, lm;          // scene preprocessing, per stage
inline A l0_grad, l0_quant, l0_lm;          // level-0 patch build stages
inline A coarse, coarse_sim, coarse_scan;   // phase 1 (scan timers are CPU time)
inline A cap, gcap, inter, l0build, l0ref, sortfin;
inline A match_total, finds;
inline A cnt_coarse_hits, cnt_l0_cands;
// shm_find() phases (shm_api.cpp)
inline A api_match, api_nms, api_icp, api_verify, api_total;
inline A cnt_icp, cnt_verify;
// ICP internals (icp_refine.cpp)
inline A icp_setup, icp_corr, icp_win, icp_sincos;
inline A cnt_icp_vec, cnt_icp_scalar;
inline A cnt_icp_iters, cnt_icp_feat;
// verify sub-stages (shm_api.cpp)
inline A v_warp, v_ncc, v_shape, v_drop, v_orient, v_snap, v_pairs, v_pol;

// Candidate dump (reviewer P0.2/P0.3): when the shm_prof harness opens a dump
// file here (env SHM_PROF_DUMP), match() writes one 28-byte record per
// candidate: {int32 phase, int32 x, int32 y, int32 template_id, float score,
// int32 tl_x, int32 tl_y}. x,y are level-0 crop-top-left coords (coarse scan
// position mapped through the pyramid, mirroring the pipeline's own *2+1);
// tl_x/tl_y are the variant's level-0 crop offsets, so the caller-frame centre
// is x - tl_x + anchor_x - occl_pad (anchor known, occl_pad one constant to
// calibrate). phase 1 = coarse hits, phase 2 = level-0 candidates (after the
// per-group cap). Written only from the sequential counting loops around the
// parallel regions, so no locking.
inline FILE *dump = nullptr;
inline void dump_rec(int phase, int x, int y, int tid, float score, int tlx, int tly)
{
    if (!dump) return;
    int rec[7];
    rec[0] = phase; rec[1] = x; rec[2] = y; rec[3] = tid;
    std::memcpy(&rec[4], &score, sizeof(float));
    rec[5] = tlx; rec[6] = tly;
    std::fwrite(rec, sizeof(rec), 1, dump);
}

struct T
{
    A &slot;
    std::chrono::steady_clock::time_point t0;
    explicit T(A &s) : slot(s), t0(std::chrono::steady_clock::now()) {}
    ~T()
    {
        slot.add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                     std::chrono::steady_clock::now() - t0).count());
    }
};
} // namespace shmprof

#define PROF(obj, name) shmprof::T obj(shmprof::name)
#define PROF_COUNT(name) shmprof::name.add(1)
#define PROF_ADD(name, v) shmprof::name.add(v)
#define PROF_DUMP(phase, x, y, tid, score, tlx, tly) shmprof::dump_rec(phase, x, y, tid, score, tlx, tly)

#endif // SHM_PROFILE
#endif // SHM_PROF_H
