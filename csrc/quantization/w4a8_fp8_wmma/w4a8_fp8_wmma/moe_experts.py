"""vLLM modular-MoE experts backend for the W4A8-FP8 WMMA grouped HIP op (gfx1201).

This is the MoE analogue of ``vllm_adapter.py`` (which hooks the *dense*
``_POSSIBLE_KERNELS[ROCM]`` path). An AWQ-4bit MoE model on ROCm routes its
expert layers through ``AWQMarlinMoEMethod``, which builds a *modular kernel* with
a ``FusedMoEExperts`` class chosen by an oracle (``select_wna16_moe_backend``).
``register_moe()`` installs a **surgical** hook on gfx12x: it wraps
``AWQMarlinMoEMethod.__init__`` to swap in our ``W4A8Fp8WmmaExperts`` (only for
supported AWQ-asym-4bit configs) and patches ``convert_to_wna16_moe_kernel_format``
/ ``make_wna16_moe_kernel`` in the ``awq_marlin`` namespace only. It deliberately
does NOT touch the shared ``int_wna16`` oracle, because GPTQ and compressed-tensors
MoE go through the same oracle and must stay on Marlin. Unsupported AWQ configs
(symmetric, odd group size, ...) keep the stock Marlin selection.

What the experts class does (``W4A8Fp8WmmaExperts.apply``): the whole gated MoE,
composed from our one validated grouped GEMM op
(``torch.ops.w4a8_fp8_wmma.mmq_fp8_moe_gemm``):

    moe_align_block_size(topk_ids, block_m, E)
      -> gemm1 (w13)  : grouped op, gathers x by sorted_token_ids//top_k
      -> silu_and_mul : (P, 2*inter) -> (P, inter)   [vLLM activation op]
      -> gemm2 (w2)   : grouped op, identity-gather (top_k=1, sorted_ids=arange)
      -> scatter-reduce: fp32 index_add over tokens, weighted by topk_weights

The grouped op outputs in the *padded-sorted* layout (one row per padded
(token, expert-slot)); we keep the entire chain in that layout and only fold
back to (M, K) at the final scatter-reduce, which avoids depending on Marlin's
internal gather/scatter conventions.

Weight layout: AWQ MoE weights arrive packed-along-output with AWQ bit order.
``_awq_moe_to_op_layout`` converts each of w13/w2 to our op's layout
``w_packed (E, N, K//8)`` / ``scales (E, N, K//group)`` fp16 /
``zeros (E, N//8, K//group)`` int32 — the same convention the dense AWQ path was
validated against (``_convert_awq_to_standard_format`` + the AutoGPTQ repack).
"""
import logging
import os

import torch

logger = logging.getLogger(__name__)

# AWQ packs the 8 nibbles of each int32 in this logical order (matches
# vllm awq_marlin._REVERSE_AWQ_PACK_ORDER).
_REVERSE_AWQ_PACK_ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


# --------------------------------------------------------------------------- #
# env / platform helpers
# --------------------------------------------------------------------------- #
def _on_gfx12x() -> bool:
    try:
        from vllm.platforms.rocm import on_gfx12x
        return on_gfx12x()
    except Exception:
        return False


def _moe_enabled() -> bool:
    """MoE path on iff the master flag and the MoE-specific flag are both set."""
    if os.environ.get("VLLM_ROCM_USE_W4A8_FP8_WMMA", "1") != "1":
        return False
    return os.environ.get("VLLM_ROCM_W4A8_FP8_WMMA_MOE", "1") == "1"


def _moe_version() -> int:
    """Grouped-kernel version: 5 = fp8 WMMA (default), 0 = scalar golden (debug)."""
    return int(os.environ.get("VLLM_ROCM_W4A8_FP8_WMMA_MOE_VERSION", "5"))


def _choose_block_m(M: int, top_k: int, num_experts: int) -> int:
    """moe_align block size = our v5 tile M (16/32/64). Pick the smallest that
    keeps per-expert occupancy reasonable, mirroring fused_marlin_moe's heuristic
    but constrained to our kernel's allowed tile sizes."""
    block_m = 64
    for bm in (16, 32, 64):
        block_m = bm
        if num_experts > 0 and M * top_k / num_experts / bm < 0.9:
            break
    return block_m


# --------------------------------------------------------------------------- #
# AWQ MoE weight conversion -> our grouped-op layout
# --------------------------------------------------------------------------- #
def _awq_to_op_layout_single(
    qw_e: torch.Tensor,   # (K, N//pf) int32, AWQ-packed along output, AWQ order
    sc_e: torch.Tensor,   # (K//group, N)
    qz_e: torch.Tensor,   # (K//group, N//pf) int32, AWQ-packed along output
    pf: int,
    size_bits: int,
    rev: torch.Tensor,    # (pf,) long  reverse-awq order
    shifts: torch.Tensor, # (pf,) int32 = [0, b, 2b, ...]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert ONE expert's AWQ tensors to our op layout. Per-expert (not
    batched over E) to bound the transient unpacked-weight memory."""
    mask = (1 << size_bits) - 1
    K, Np = qw_e.shape
    N = Np * pf
    Gz = qz_e.shape[0]                                  # num groups (= K // group)
    dev = qw_e.device

    # ---- qweight: unpack AWQ -> (K, N) uint4, fix AWQ nibble order ----
    uw = (qw_e.unsqueeze(-1) >> shifts) & mask         # (K, Np, pf)
    uw = uw[:, :, rev].reshape(K, N)                   # (K, N) natural channels
    uw = uw.t().contiguous().to(torch.int32)           # (N, K)
    # repack along K (input), standard nibble order: nibble j = input k8*pf + j
    w_packed = torch.zeros((N, K // pf), dtype=torch.int32, device=dev)
    for j in range(pf):
        w_packed |= (uw[:, j::pf] & mask) << (j * size_bits)

    # ---- scales: (G, N) -> (N, G) fp16 ----
    scales_op = sc_e.t().contiguous().to(torch.float16)

    # ---- qzeros: unpack AWQ -> (G, N) uint4 -> (N, G) -> pack along N ----
    uz = (qz_e.unsqueeze(-1) >> shifts) & mask         # (G, N//pf, pf)
    uz = uz[:, :, rev].reshape(Gz, N)                  # (G, N) natural channels
    uz = uz.t().contiguous().to(torch.int32)           # (N, G)
    zeros_op = torch.zeros((N // pf, Gz), dtype=torch.int32, device=dev)
    for j in range(pf):
        zeros_op |= (uz[j::pf, :] & mask) << (j * size_bits)

    return w_packed, scales_op, zeros_op


def _awq_moe_to_op_layout(
    qweight: torch.Tensor,  # (E, K, N//pf) int32
    scales: torch.Tensor,   # (E, K//group, N)
    qzeros: torch.Tensor,   # (E, K//group, N//pf) int32
    group_size: int,
    size_bits: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched (looped over E) AWQ -> our op layout. Returns
    w_packed (E, N, K//pf) int32, scales (E, N, K//group) fp16,
    zeros (E, N//pf, K//group) int32."""
    pf = 32 // size_bits
    E, K, Np = qweight.shape
    dev = qweight.device
    rev = torch.tensor(_REVERSE_AWQ_PACK_ORDER[:pf], dtype=torch.long, device=dev)
    shifts = torch.arange(0, 32, size_bits, dtype=torch.int32, device=dev)

    wq_l, sc_l, zp_l = [], [], []
    for e in range(E):
        wpe, spe, zpe = _awq_to_op_layout_single(
            qweight[e], scales[e], qzeros[e], pf, size_bits, rev, shifts)
        wq_l.append(wpe)
        sc_l.append(spe)
        zp_l.append(zpe)
    return (torch.stack(wq_l).contiguous(),
            torch.stack(sc_l).contiguous(),
            torch.stack(zp_l).contiguous())


def _supported_group_size(gs: int) -> bool:
    return gs is not None and gs >= 16 and gs <= 128 and gs % 16 == 0


# --------------------------------------------------------------------------- #
# modular-kernel experts class
# --------------------------------------------------------------------------- #
def _build_experts_class():
    """Build the experts class lazily so importing this module never requires
    vLLM (register_moe imports it only inside the EngineCore)."""
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceNoOP,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kInt4Static,
        kInt4Static32,
        kInt4Static32Asym,
        kInt4StaticAsym,
    )
    from vllm.platforms import current_platform

    _SUPPORTED_W = {kInt4Static, kInt4Static32, kInt4StaticAsym, kInt4Static32Asym}

    class W4A8Fp8WmmaExperts(mk.FusedMoEExpertsModular):
        """RDNA4 FP8-WMMA grouped GEMM experts for AWQ-4bit (uint4 + zero points)."""

        # -- oracle support gates -------------------------------------------- #
        @staticmethod
        def _supports_current_device() -> bool:
            return current_platform.is_rocm() and _on_gfx12x()

        @staticmethod
        def _supports_no_act_and_mul() -> bool:
            # We do gemm1(2*inter) -> silu_and_mul -> gemm2; gated only.
            return False

        @staticmethod
        def _supports_quant_scheme(weight_key, activation_key) -> bool:
            # int4 weight-only (bf16/fp16 activations). The oracle passes
            # kInt4Static for AWQ MoE; accept the asym variants too.
            if activation_key is not None:
                return False
            return weight_key in _SUPPORTED_W

        @staticmethod
        def _supports_activation(activation) -> bool:
            return activation in (MoEActivation.SILU, MoEActivation.GELU,
                                  MoEActivation.GELU_TANH)

        @staticmethod
        def _supports_parallel_config(moe_parallel_config) -> bool:
            return not (
                moe_parallel_config.use_fi_nvl_two_sided_kernels
                or moe_parallel_config.use_fi_nvl_one_sided_kernels
            )

        @staticmethod
        def activation_format() -> "mk.FusedMoEActivationFormat":
            return mk.FusedMoEActivationFormat.Standard

        def finalize_weight_and_reduce_impl(self) -> "mk.TopKWeightAndReduce":
            # apply() does the topk-weight multiply + reduce itself.
            return TopKWeightAndReduceNoOP()

        # -- problem size / workspaces --------------------------------------- #
        def moe_problem_size(self, a1, w1, w2, topk_ids):
            # w1 = w13 (E, 2*inter, K//8); w2 (E, hidden, inter//8). N here is the
            # intermediate size (inter), K is hidden, both un-packed.
            assert w1.dim() == 3 and w2.dim() == 3
            E = w1.size(0)
            K = a1.size(-1)
            N = w2.size(2) * 8           # inter (w2 packs inter//8 along last dim)
            assert a1.dim() == 2 and topk_ids.size(0) == a1.size(0)
            M = a1.size(0)
            topk = topk_ids.size(1)
            return E, M, N, K, topk

        def workspace_shapes(self, M, N, K, topk, global_num_experts,
                             local_num_experts, expert_tokens_meta, activation):
            # apply() allocates its own padded-sorted scratch; these only size the
            # framework's (aliased) output buffer, whose real shape is (M, K).
            workspace1 = (M * topk, max(N, K))
            workspace2 = (M * topk, N)
            output = (M, K)
            return (workspace1, workspace2, output)

        # -- the MoE itself -------------------------------------------------- #
        def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
                  activation, global_num_experts, expert_map, a1q_scale, a2_scale,
                  workspace13, workspace2, expert_tokens_meta,
                  apply_router_weight_on_input):
            import w4a8_fp8_wmma
            from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
                moe_align_block_size,
            )

            # Python wrapper: (x, w_packed, scales, sorted_token_ids, expert_ids,
            # num_tokens_post_padded, top_k, block_m, version=, w_zeros=). It
            # reorders w_zeros into the raw op's 4th-arg slot for us.
            mmq = w4a8_fp8_wmma.mmq_fp8_moe_gemm
            M = hidden_states.size(0)
            K = hidden_states.size(-1)
            top_k = topk_ids.size(1)
            E_local = w1.size(0)
            dev = hidden_states.device
            version = _moe_version()

            # The op requires fp16 scales; convert defensively (no-op if already
            # fp16) so a bf16-stored scale tensor still works.
            w1_s = self.w1_scale
            w2_s = self.w2_scale
            if w1_s.dtype != torch.float16:
                w1_s = w1_s.to(torch.float16)
            if w2_s.dtype != torch.float16:
                w2_s = w2_s.to(torch.float16)
            w1_zp = self.w1_zp if self.w1_zp is not None else \
                torch.empty(0, dtype=torch.int32, device=dev)
            w2_zp = self.w2_zp if self.w2_zp is not None else \
                torch.empty(0, dtype=torch.int32, device=dev)

            block_m = _choose_block_m(M, top_k, E_local)
            # pad_sorted_ids=True rounds the sorted_ids length up to a multiple
            # of block_m, which our op's binding requires (P % block_m == 0 and
            # expert_ids has exactly P/block_m blocks). The trailing rows beyond
            # num_tokens_post_padded (ntp) are left uninitialised by the C op, so
            # every consumer below also masks rows by (row < ntp).
            sorted_ids, expert_ids, ntp = moe_align_block_size(
                topk_ids, block_m, global_num_experts, expert_map,
                pad_sorted_ids=True, ignore_invalid_experts=True)
            P = sorted_ids.size(0)

            x = hidden_states
            if apply_router_weight_on_input:
                assert top_k == 1, "router-weight-on-input requires top_k==1"
                x = x * topk_weights.reshape(M, 1).to(x.dtype)
            x16 = x.to(torch.float16) if x.dtype != torch.float16 else x
            x16 = x16.contiguous()

            # gemm1 (w13): padded-sorted (P, 2*inter)
            out1 = mmq(x16, w1, w1_s, sorted_ids, expert_ids, ntp,
                       top_k, block_m, version=version, w_zeros=w1_zp)

            # gate * up -> (P, inter)
            act_dim = self.adjust_N_for_activation(out1.size(1), activation)
            buf2 = torch.empty((P, act_dim), dtype=torch.float16, device=dev)
            self.activation(activation, buf2, out1)

            # gemm2 (w2): identity-gather (each padded row is its own activation,
            # so top_k=1 and the gather index = row). A row is "real" iff it is a
            # non-sentinel token (sorted_ids < num_valid) AND within ntp (the C op
            # leaves [ntp, P) uninitialised). Non-real rows get a sentinel (>= P)
            # so the op skips them rather than reading garbage gemm1 padding rows.
            num_valid = M * top_k
            row_idx = torch.arange(P, dtype=torch.int32, device=dev)
            valid = (sorted_ids < num_valid) & (row_idx < ntp)
            ident = torch.where(
                valid, row_idx, torch.full((P,), P, dtype=torch.int32, device=dev))
            out2 = mmq(buf2, w2, w2_s, ident, expert_ids, ntp,
                       1, block_m, version=version, w_zeros=w2_zp)

            # scatter-reduce over tokens, weighted by topk_weights, fp32 accumulate
            slots = sorted_ids[valid].long()
            tokens = slots // top_k
            contrib = out2[valid].to(torch.float32)
            if not apply_router_weight_on_input:
                w = topk_weights.reshape(-1)[slots].to(torch.float32).unsqueeze(1)
                contrib = contrib * w
            acc = torch.zeros((M, K), dtype=torch.float32, device=dev)
            acc.index_add_(0, tokens, contrib)
            output.copy_(acc.to(output.dtype))

    return W4A8Fp8WmmaExperts


# Lazily-built singleton (so the class body's vLLM imports run only at register).
_EXPERTS_CLS = None


def get_experts_cls():
    global _EXPERTS_CLS
    if _EXPERTS_CLS is None:
        _EXPERTS_CLS = _build_experts_class()
    return _EXPERTS_CLS


# --------------------------------------------------------------------------- #
# AWQ-MoE hook (surgical: only AWQMarlinMoEMethod, never GPTQ / compressed-tensors)
# --------------------------------------------------------------------------- #
class _W4A8MoEBackend:
    """Sentinel standing in for a WNA16MoEBackend enum member (the enum can't be
    extended at runtime). Carries `.value`/`.name` for logging + identity; used as
    the dispatch key for our patched convert/make in the awq_marlin namespace."""
    value = "W4A8_FP8_WMMA"
    name = "W4A8_FP8_WMMA"

    def __repr__(self):
        return "WNA16MoEBackend.W4A8_FP8_WMMA"


W4A8_FP8_WMMA_BACKEND = _W4A8MoEBackend()

_MOE_REGISTERED = False
_OVERRIDE_LOGGED = False


def register_moe(verbose: bool = True) -> bool:
    """Route AWQ-4bit asymmetric MoE expert layers on gfx12x to our grouped
    FP8-WMMA kernel. Idempotent; no-op off gfx12x or when disabled.

    Surgical, NOT a global oracle patch: the WNA16 MoE oracle
    (`int_wna16._get_priority_backends`/`backend_to_kernel_cls`) is shared by
    GPTQ (auto_gptq), AWQ (awq_marlin) AND compressed-tensors MoE — prepending a
    backend there would hijack the other two (they also pass `kInt4Static`) and
    crash in their own un-patched `convert_to_wna16_moe_kernel_format`. Instead we
    only:
      - wrap `AWQMarlinMoEMethod.__init__` to override `wna16_moe_backend` /
        `experts_cls` to ours when the layer is a supported AWQ-asym-4bit MoE; and
      - patch `convert_to_wna16_moe_kernel_format` / `make_wna16_moe_kernel` in the
        `awq_marlin` namespace ONLY (dispatching on our sentinel / class).
    GPTQ and compressed-tensors MoE are left entirely on Marlin.
    """
    global _MOE_REGISTERED
    if _MOE_REGISTERED:
        return True
    if not _moe_enabled():
        if verbose:
            print("[w4a8_fp8_wmma] MoE disabled via env")
        return False
    if not _on_gfx12x():
        if verbose:
            print("[w4a8_fp8_wmma] MoE: not gfx12x, leaving AWQ MoE on Marlin")
        return False

    import w4a8_fp8_wmma  # noqa: F401  (ensure the op is loaded)
    import vllm.model_executor.layers.fused_moe.modular_kernel as mk
    from vllm.model_executor.layers.quantization import awq_marlin
    from vllm.model_executor.layers.quantization.awq_marlin import (
        AWQMarlinConfig,
        AWQMarlinMoEMethod,
    )

    our_experts_cls = get_experts_cls()

    _orig_init = AWQMarlinMoEMethod.__init__
    _orig_convert = awq_marlin.convert_to_wna16_moe_kernel_format
    _orig_make = awq_marlin.make_wna16_moe_kernel

    def _patched_init(self, quant_config, moe):
        _orig_init(self, quant_config, moe)
        try:
            ok = (
                isinstance(quant_config, AWQMarlinConfig)
                and getattr(quant_config, "zero_point", False)
                and quant_config.weight_bits == 4
                and _supported_group_size(quant_config.group_size)
            )
        except Exception:
            ok = False
        if ok:
            self.wna16_moe_backend = W4A8_FP8_WMMA_BACKEND
            self.experts_cls = our_experts_cls
            global _OVERRIDE_LOGGED
            if verbose and not _OVERRIDE_LOGGED:
                _OVERRIDE_LOGGED = True
                print("[w4a8_fp8_wmma] AWQ MoE -> W4A8Fp8WmmaExperts "
                      f"(g={quant_config.group_size}); grouped FP8-WMMA path")

    def _patched_convert(backend, layer, quant_config, input_dtype, w13, w2,
                         w13_scale, w2_scale, w13_g_idx=None, w2_g_idx=None,
                         w13_qzeros=None, w2_qzeros=None, w13_bias=None,
                         w2_bias=None):
        if backend is not W4A8_FP8_WMMA_BACKEND:
            return _orig_convert(
                backend, layer, quant_config, input_dtype, w13, w2, w13_scale,
                w2_scale, w13_g_idx, w2_g_idx, w13_qzeros, w2_qzeros, w13_bias,
                w2_bias)

        if w13_qzeros is None or w2_qzeros is None:
            raise ValueError(
                "W4A8 FP8 WMMA MoE requires AWQ zero points (asymmetric uint4).")
        gs = quant_config.group_size
        bits = quant_config.weight_bits
        if not _supported_group_size(gs):
            raise ValueError(
                f"W4A8 FP8 WMMA MoE: group_size={gs} unsupported "
                "(need multiple of 16 in [16,128]).")

        w13_p, w13_s, w13_z = _awq_moe_to_op_layout(w13, w13_scale, w13_qzeros,
                                                    gs, bits)
        w2_p, w2_s, w2_z = _awq_moe_to_op_layout(w2, w2_scale, w2_qzeros, gs, bits)
        E = w13.shape[0]
        empty_si = torch.empty((E, 0), dtype=torch.int32, device=w13.device)
        return (w13_p, w2_p, w13_s, w2_s, None, None, empty_si, empty_si,
                w13_z, w2_z, None, None, w13_bias, w2_bias)

    def _patched_make(moe_quant_config, moe_config, experts_cls,
                      is_k_full=False, w13_g_idx=None, w2_g_idx=None,
                      w13_g_idx_sort_indices=None, w2_g_idx_sort_indices=None,
                      routing_tables=None):
        # NOTE: the param MUST be named `experts_cls` — _setup_kernel calls
        # make_wna16_moe_kernel(..., experts_cls=...) by keyword. The closure's
        # own class is `our_experts_cls` to avoid shadowing.
        if experts_cls is not our_experts_cls:
            return _orig_make(
                moe_quant_config, moe_config, experts_cls, is_k_full,
                w13_g_idx, w2_g_idx, w13_g_idx_sort_indices,
                w2_g_idx_sort_indices, routing_tables)
        from vllm.model_executor.layers.fused_moe.all2all_utils import (
            maybe_make_prepare_finalize,
        )
        prepare_finalize = maybe_make_prepare_finalize(
            moe=moe_config, quant_config=moe_quant_config,
            routing_tables=routing_tables, allow_new_interface=True,
            use_monolithic=False)
        assert prepare_finalize is not None
        experts = our_experts_cls(moe_config=moe_config,
                                  quant_config=moe_quant_config)
        return mk.FusedMoEKernel(prepare_finalize, experts)

    AWQMarlinMoEMethod.__init__ = _patched_init
    awq_marlin.convert_to_wna16_moe_kernel_format = _patched_convert
    awq_marlin.make_wna16_moe_kernel = _patched_make

    _MOE_REGISTERED = True
    if verbose:
        print("[w4a8_fp8_wmma] AWQ MoE hook installed (gfx12x): supported "
              "AWQ-4bit asym experts -> grouped FP8-WMMA; GPTQ/CT untouched")
    return True
