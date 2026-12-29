# Potato Assist app image: four llama.cpp-family engines built for the Raspberry Pi 5 (Cortex-A76), Phonon and
# tiny-voca text to speech, plus the controller. CI builds it natively on arm64 runners; it can also be built on any arm64 Docker host with
#   docker build -t potato-assist potato_assist
# The engine stages build in parallel; BUILD_JOBS is per stage.
ARG BUILD_JOBS=2
ARG CPU_FLAGS="-mcpu=cortex-a76"

# ---- engine 1: ik_llama.cpp (Bonsai 2 ternary models, PQ2_0 / Q2_0)
FROM debian:trixie AS ik
ARG BUILD_JOBS
ARG CPU_FLAGS
# main 2026-10-23; includes the Bonsai Q2_0/PQ2_0 output fix (3d7b18cf0).
ARG IK_LLAMA_SHA=804ee29c28a5e892df6e84941cb78628ed4c266c
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN git init ik \
    && git -C ik remote add origin https://github.com/ikawrakow/ik_llama.cpp.git \
    && git -C ik fetch --depth 1 origin "${IK_LLAMA_SHA}" \
    && git -C ik checkout --detach FETCH_HEAD
# Self-speculative decoding (ngram/suffix) with the vision projector loaded, for text-only contexts.
COPY ik-patches /src/ik-patches
RUN git -C ik apply /src/ik-patches/*.patch
# Potato OS ik profile: KleidiAI off, IQK FA for all quants, LTO; static, no BLAS.
RUN cmake -S ik -B build \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF -DGGML_LTO=ON -DGGML_OPENMP=ON \
        -DGGML_CPU_KLEIDIAI=OFF -DGGML_IQK_FA_ALL_QUANTS=ON -DLLAMA_BUILD_TESTS=OFF \
        "-DCMAKE_C_FLAGS=-fno-strict-aliasing ${CPU_FLAGS}" \
        "-DCMAKE_CXX_FLAGS=-fno-strict-aliasing ${CPU_FLAGS}" \
    && cmake --build build --config Release -j "${BUILD_JOBS}" --target llama-server

# ---- engine 2: millie-runtime + the Potato OS patch series (Millie 1.1, hot experts on the CPU)
FROM debian:trixie AS millie
ARG BUILD_JOBS
ARG CPU_FLAGS
ARG MILLIE_SHA=8b55b878dece729827039460741340c46c2bf153
ARG MILLIE_ARCHIVE_SHA256=892300a1603e79806c2dbb1f945dd9d137af4a3ba5ee0646cc400850c9305e93
ARG PATCH_SERIES_SHA256=520266146a39409ee7e26dab032be9e30762ae8f43513b1d1ab429e466b958ba
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake curl ca-certificates patch \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY millie-patches /src/patches
# On top of the series: LoRA adapters with hot experts (non-expert tensors only).
COPY millie-local-patches /src/local-patches
RUN curl -fsSL -o millie.tar.gz "https://github.com/llmsforall/millie-runtime/archive/${MILLIE_SHA}.tar.gz" \
    && echo "${MILLIE_ARCHIVE_SHA256}  millie.tar.gz" | sha256sum -c - \
    && [ "$(cat patches/*.patch | sha256sum | cut -d' ' -f1)" = "${PATCH_SERIES_SHA256}" ] \
    && tar -xzf millie.tar.gz && mv "millie-runtime-${MILLIE_SHA}" millie \
    && for p in patches/*.patch local-patches/*.patch; do patch -p1 --forward --batch --silent -d millie -i "/src/$p"; done \
    # GCC spells function-level arch extensions "+i8mm"; the series was written for clang (Apple, NDK).
    && grep -rl 'target("i8mm")' millie/ggml/src | xargs -r sed -i 's/target("i8mm")/target("+i8mm")/g'
RUN cmake -S millie -B build \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF -DGGML_LTO=ON -DGGML_OPENMP=ON -DGGML_CPU_KLEIDIAI=OFF \
        -DLLAMA_HOT_CPU=ON -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF \
        "-DCMAKE_C_FLAGS=${CPU_FLAGS}" "-DCMAKE_CXX_FLAGS=${CPU_FLAGS}" \
    && cmake --build build --config Release -j "${BUILD_JOBS}" --target llama-server

# ---- engine 3: a newer ik_llama.cpp for ternary LFM3 (Q2_0 repacked to Q2_0_R8 at load). Separate from engine 1, whose
# version the Bonsai models were tested with.
FROM debian:trixie AS iklfm3
ARG BUILD_JOBS
ARG CPU_FLAGS
# main 2026-12-28; LFM3 text (#2782) is merged.
ARG IK_LFM3_SHA=4502d8ede3013217de369d95cf4f34457e0fab95
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN git init ik \
    && git -C ik remote add origin https://github.com/ikawrakow/ik_llama.cpp.git \
    && git -C ik fetch --depth 1 origin "${IK_LFM3_SHA}" \
    && git -C ik checkout --detach FETCH_HEAD
# 0001: LFM3-VL images (ik PR #3036, not merged yet, rebased). 0002: apply the Hadamard rotations on LFM3; without it
# the model loads but writes garbage. 0003 to 0005 make reading faster with bit-identical results: 0003 unpacks the 2-bit
# weights once per prompt batch instead of every 8 tokens, 0004 is an 8x4 kernel in assembly with tiles that fit the
# first level cache, 0005 the rotation in NEON and in place. 0006 runs Inkling 2 Mini Potato Ternary: Hadamard blocks per
# weight, experts read from the SSD as soon as the router chose them and the most used ones when the server starts, an
# output layer in two steps (a ternary copy picks the candidates), and faster kernels for its weight types. It changes how
# PTQ1_0_R8 is packed on ARM, so the file that llama-quantize repacks for this app only works with this build.
COPY ik-lfm3-patches /src/ik-lfm3-patches
RUN git -C ik apply /src/ik-lfm3-patches/*.patch
RUN cmake -S ik -B build \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF -DGGML_LTO=ON -DGGML_OPENMP=ON \
        -DGGML_CPU_KLEIDIAI=OFF -DGGML_IQK_FA_ALL_QUANTS=ON -DLLAMA_BUILD_TESTS=OFF \
        "-DCMAKE_C_FLAGS=-fno-strict-aliasing ${CPU_FLAGS}" \
        "-DCMAKE_CXX_FLAGS=-fno-strict-aliasing ${CPU_FLAGS}" \
    && cmake --build build --config Release -j "${BUILD_JOBS}" --target llama-server llama-quantize \
    && strip build/bin/llama-quantize

# ---- engine 4: mainline llama.cpp (LFM3 / LFM3-VL)
FROM debian:trixie AS llama
ARG BUILD_JOBS
ARG CPU_FLAGS
# b13747, 2026-12-28.
ARG LLAMA_CPP_SHA=6a1e889f728c662bff50916d71152465b059c69f
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN git init llama \
    && git -C llama remote add origin https://github.com/ggml-org/llama.cpp.git \
    && git -C llama fetch --depth 1 origin "${LLAMA_CPP_SHA}" \
    && git -C llama checkout --detach FETCH_HEAD
# Static, no BLAS, no HTTPS (models arrive through the controller); Q4_0 is repacked for the A76 at load.
# LLAMA_USE_PREBUILT_UI: else the build downloads the latest llama.cpp web page, which may not fit this commit. The app has
# its own page.
RUN cmake -S llama -B build \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=OFF -DGGML_LTO=ON -DGGML_OPENMP=ON -DGGML_CPU_KLEIDIAI=OFF \
        -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
        "-DCMAKE_C_FLAGS=${CPU_FLAGS}" "-DCMAKE_CXX_FLAGS=${CPU_FLAGS}" \
    && cmake --build build --config Release -j "${BUILD_JOBS}" --target llama-server

# ---- text to speech: Gradium's Phonon server (Apache-2.0 / MIT), as published by xn-ptts' CI, pinned by digest.
# It downloads Phonon 31m (Apache-2.0) from Hugging Face on first start, into /share/potato-assist/phonon.
FROM ghcr.io/gradium-ai/ptts-openai-server:0.7.0@sha256:806af0149e6520c8dec95f21c7847d7728c5ecff22b83b61f25e1c782705f5d9 AS phonon

# ---- text to speech, second engine: tiny-voca (Apache-2.0) runs in the controller on Debian's ONNX Runtime. This
# stage fetches its phonemizer, dizione (Apache-2.0), pinned and checked; the model downloads on first use (tinyvoca.py).
FROM debian:trixie-slim AS dizione
ARG DIZIONE_SHA=8cd889e4de7be6bd1dd2e6891344a0729fa14dd4
ARG DIZIONE_ARCHIVE_SHA256=3ea4e282b8f0f6f38b2199bf2a85e784fcd78f3b08f2ceb2ceafcbcb338ddf35
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/dizione.tar.gz "https://github.com/n4ze3m/dizione/archive/${DIZIONE_SHA}.tar.gz" \
    && echo "${DIZIONE_ARCHIVE_SHA256}  /tmp/dizione.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/dizione.tar.gz -C /tmp \
    && mkdir -p /opt/dizione \
    && cp -r "/tmp/dizione-${DIZIONE_SHA}/src/dizione" "/tmp/dizione-${DIZIONE_SHA}/LICENSE" /opt/dizione/

# ---- the app
FROM debian:trixie-slim
ARG CPU_FLAGS
ARG IK_LLAMA_SHA=804ee29c28a5e892df6e84941cb78628ed4c266c
ARG MILLIE_SHA=8b55b878dece729827039460741340c46c2bf153
ARG IK_LFM3_SHA=4502d8ede3013217de369d95cf4f34457e0fab95
ARG LLAMA_CPP_SHA=6a1e889f728c662bff50916d71152465b059c69f
ARG DIZIONE_SHA=8cd889e4de7be6bd1dd2e6891344a0729fa14dd4
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl ca-certificates jq python3 python3-aiohttp python3-yaml \
        libmp3lame0 libopus0 python3-numpy python3-onnxruntime \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ik /src/build/bin/llama-server /opt/engines/ik/
COPY --from=millie /src/build/bin/llama-server /opt/engines/millie/
COPY --from=iklfm3 /src/build/bin/llama-server /src/build/bin/llama-quantize /opt/engines/iklfm3/
COPY --from=llama /src/build/bin/llama-server /opt/engines/llama/
COPY --from=phonon /usr/local/bin/ptts-openai-server /opt/phonon/
COPY --from=dizione /opt/dizione /opt/dizione
COPY www /www
COPY controller.py ollama_api.py grouped_context.py spoken_times.py call_checks.py json_schema_to_grammar.py voice.py wakeword.py tinyvoca.py expert_files.py inkling2_heat.json run.sh /
RUN chmod 755 /run.sh /opt/engines/*/* /opt/phonon/* \
    && echo "CPU_FLAGS=${CPU_FLAGS} IK_LLAMA_SHA=${IK_LLAMA_SHA} MILLIE_SHA=${MILLIE_SHA} IK_LFM3_SHA=${IK_LFM3_SHA} LLAMA_CPP_SHA=${LLAMA_CPP_SHA} PHONON=ptts-openai-server-0.7.0 DIZIONE_SHA=${DIZIONE_SHA}" \
        > /etc/potato-assist-build

CMD ["/run.sh"]
