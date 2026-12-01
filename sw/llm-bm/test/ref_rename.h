// Force-included (-include) when compiling src/kernels_ref.c for the unit tests:
// the reference kernels get ref_* names so they link next to the fast ones.
#define kernels_pack_bytes ref_kernels_pack_bytes
#define kernels_pack ref_kernels_pack
#define k_matmul_q8 ref_matmul_q8
#define k_quantize_q8 ref_quantize_q8
#define k_embed ref_embed
#define k_rmsnorm ref_rmsnorm
#define k_rope ref_rope
#define k_attention ref_attention
#define k_kv_store ref_kv_store
#define k_swiglu ref_swiglu
#define k_residual_add ref_residual_add
#define k_argmax ref_argmax
#define k_matmul_q8_packed ref_matmul_q8_packed
