# Source before running Fuchsia or the benchmarks.
#
# HF_HUB_DISABLE_XET=1 is not cosmetic: with Xet enabled, model loading
# intermittently blocks forever on a unix socket to the Xet daemon (observed
# 2026-08-27 -- process asleep, 0% CPU, one unix socket open, no timeout).
# Everything is cached locally, so Xet buys us nothing and costs reliability.
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}    # set 0 when you need to fetch
