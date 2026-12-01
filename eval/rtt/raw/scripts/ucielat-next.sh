#!/bin/bash
until grep -q UCIELAT_CHAIN_DONE ~/ucielat-chain.log; do sleep 10; done
B=~/chipyard-iris-m7n8fix/sims/firesim/deploy/workloads/iris-bins-ucielat
mkdir -p $B/v1 && mv $B/*.riscv $B/v1/ && cp ~/ucielat-elfs/*.riscv $B/ && (cd $B && sha256sum -c ~/ucielat-elfs/SHA256SUMS) || { echo SWAP_FAILED; exit 1; }
rm -f ~/ucielat-abort ~/ucielat-keep
exec ~/ucielat-chain2.sh 3072 16 32 166 332 664 1328 83
