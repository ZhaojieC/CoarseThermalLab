set -eu
mkdir -p build
export TEXMFVAR="$PWD/build/texvar" TEXMFCONFIG="$PWD/build/texconf"
export SOURCE_DATE_EPOCH=1798488000 FORCE_SOURCE_DATE=1
export MPLCONFIGDIR="$PWD/build/mpl" XDG_CACHE_HOME="$PWD/build/cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENMM_CPU_THREADS=1
python lesson.py
for pass in 1 2; do
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build LESSON.tex > "build/pass$pass.log"
done
cp build/LESSON.pdf LESSON.pdf
