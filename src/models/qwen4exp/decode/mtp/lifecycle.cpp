// src/models/qwen4exp/decode/mtp/lifecycle.cpp - see include/basalt/models/qwen4exp/decode/mtp.hpp.
#include "common.hpp"

namespace basalt::core {

using namespace mtp_detail;

MtpDrafter::~MtpDrafter() {
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cs2_) cudaStreamSynchronize(cs2_);
    if (cs3_) cudaStreamSynchronize(cs3_);
    if (ev_done_) cudaEventDestroy(ev_done_);
    for (auto& e : prefill_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : prefill_dev_exec_) if (e) cudaGraphExecDestroy(e);
    if (pf_dev_) cudaFree(pf_dev_);
    for (KvArena* a : store_arena_) delete a;
    for (void* a : {(void*) seg_slots_, (void*) seg_rows_, (void*) seg_rows_of_, (void*) store_pt_}) if (a) cudaFree(a);
    if (rstage_) cudaFree(rstage_);
    if (rkeep_) cudaFree(rkeep_);
    if (own_R_) cudaFree(own_R_);
    if (relay_) cudaFree(relay_);
    for (float* r : pend_R_) if (r) cudaFree(r);
    for (auto& row : round_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    for (auto& row : step_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    for (auto& row : cond_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    for (auto& row : rows_exec_)
        for (auto& e : row) if (e) cudaGraphExecDestroy(e);
    for (auto& e : catch_exec_) if (e) cudaGraphExecDestroy(e);
    if (brec_dev_) cudaFree(brec_dev_);
    if (cs_) cudaStreamDestroy(cs_);
    if (cs2_) cudaStreamDestroy(cs2_);
    if (cs3_) cudaStreamDestroy(cs3_);
    if (ev_pf_) cudaEventDestroy(ev_pf_);
    if (ev_pfj_) cudaEventDestroy(ev_pfj_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (dense_) cudaFree(dense_);
    if (experts_) cudaFree(experts_);
    qsa_state_release(st_);
    if (state_arena_) cudaFree(state_arena_);
    if (arena_) cudaFree(arena_);
    if (head_logits_) cudaFree(head_logits_);
    if (dhead_) cudaFree(dhead_);
    if (q4_) cudaFree(q4_);
    if (screen_) cudaFree(screen_);
    if (screen_scr_) cudaFree(screen_scr_);
    if (dvocab_) cudaFree(dvocab_);
    if (dxids_) cudaFree(dxids_);
    if (top_scratch_) cudaFree(top_scratch_);
    if (proxy_) cudaFree(proxy_);
    if (proxy_scratch_) cudaFree(proxy_scratch_);
    if (gstamp_) cudaFree(gstamp_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_, h_bout_, h_bprob_, h_draw_, h_qids_, h_qp_, h_draw_rows_,
                     h_qids_rows_, h_qp_rows_, diag_};
    for (void* h : hosts) if (h) cudaFreeHost(h);
}


}
