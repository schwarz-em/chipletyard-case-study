// Links the weight blob into the ELF for bare-metal builds.
// BLOB_PATH is passed by the Makefile as a quoted string.
    .section .rodata.llm_blob, "a"
    .balign 4096
    .global llm_blob_start
llm_blob_start:
    .incbin BLOB_PATH
    .global llm_blob_end
llm_blob_end:

#ifdef CHECK_PATH
// The --check blob (tools/golden/pack_check.py), when the Makefile passes CHECK.
    .section .rodata.llm_check, "a"
    .balign 64
    .global llm_check_start
llm_check_start:
    .incbin CHECK_PATH
#endif
