# GoRanks: `make` builds every program into bin/, `make test` grades the sample game and compares the answers.
#
# Needs a C17 compiler (gcc or clang), make, zlib and liblzma with their static libraries.
#   Linux:   apt install build-essential zlib1g-dev liblzma-dev
#   Windows: an MSYS2 UCRT64 shell with mingw-w64-ucrt-x86_64-{gcc,zlib,xz,libiconv}, make, and diffutils for `make test`
# yyjson (the JSON reader) is in third_party/. The programs are linked statically: a built bin/ runs on a machine
# with nothing installed. bin/ and models/ must stay side by side: the programs find the models at ../models.
#
#   make BIN=out/bin             build elsewhere (then set GORANK_MODELS to the models folder to run them)
#   make LZMA_CFLAGS=-I... LZMA_LIBS=...   liblzma elsewhere than the system's
CFLAGS      ?= -O2
CFLAGS      += -std=c17 -D_DEFAULT_SOURCE -Wall -Wno-unused-function -Wno-unused-result
LDFLAGS     ?= -static
LZMA_CFLAGS ?=
LZMA_LIBS   ?= -llzma
YYJSON      := third_party/yyjson
BIN         ?= bin

# Windows: OS=Windows_NT (cmd / PowerShell make), or MSYS2's make, which does not pass OS on (uname MINGW* / MSYS*)
WINDOWS := $(if $(filter Windows_NT,$(OS))$(filter MINGW% MSYS%,$(shell uname -s 2>/dev/null)),1,)
ifeq ($(WINDOWS),1)
ifeq ($(origin CC),default)
CC     := gcc
endif
EXE    := .exe
CFLAGS += -D_FILE_OFFSET_BITS=64
ICONV  := -liconv
else
EXE    :=
ICONV  :=
endif

# The same numbers on every machine: no -march, no fused multiply-add, in every program that computes a grade.
SAME    := -O2 -ffp-contract=off

# the steps of a game's analysis (docs/HOW_IT_WORKS.md): programs that read KataGo's answers ...
JSON    := game_review analyse ai_scores engine_rank volatility viewer_export rank_moves rank_repeats_zq
# ... and programs that read only tables
PLAIN   := report phase_quality rank_phases
# the models' own programs: RC5-S-0QW (rank_curves), MS7-S-0QP (rank_stretch, rank_stretch_g), CB2-J-000's two parts
# (rank_mc2s, rank_hp)
MODEL   := rank_curves rank_stretch rank_stretch_g rank_mc2s rank_hp
# one grader per model (models/<NAME>/grade.c)
GRADERS := rc5-s-0qw ms7-s-0qp cb2-j-000
# the one command for a game: analysis, every model's grades, a table
FRONT   := goranks
ALL     := $(FRONT) $(JSON) $(PLAIN) $(MODEL) $(GRADERS)
X        = $(addprefix $(BIN)/,$(addsuffix $(EXE),$(1)))

all: $(call X,$(ALL))

$(BIN):
	mkdir -p $(BIN)

$(BIN)/yyjson.o: $(YYJSON)/yyjson.c | $(BIN)
	$(CC) $(CFLAGS) -w -c -o $@ $<

$(call X,$(JSON)): $(BIN)/%$(EXE): src/%.c src/common.h src/platform.h src/rawin.h src/phase_rule.h src/phases.h $(BIN)/yyjson.o | $(BIN)
	$(CC) $(CFLAGS) -I$(YYJSON) $(LZMA_CFLAGS) -o $@ $< $(BIN)/yyjson.o $(LZMA_LIBS) $(ICONV) -lz -lm -lpthread $(LDFLAGS)

$(call X,$(PLAIN)): $(BIN)/%$(EXE): src/%.c src/platform.h src/phases.h | $(BIN)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS) -lm

# RC5-S-0QW: the build of the model and its grading
$(call X,rank_curves): src/rank_curves.c src/phases.h $(BIN)/yyjson.o | $(BIN)
	$(CC) $(CFLAGS) $(SAME) -I$(YYJSON) -o $@ $< $(BIN)/yyjson.o $(LDFLAGS) -lm

# MS7-S-0QP: built exactly as the model was trained and frozen
$(call X,rank_stretch rank_stretch_g): $(BIN)/%$(EXE): src/%.c | $(BIN)
	$(CC) $(SAME) -std=gnu17 -static -o $@ $< -lm -lpthread

# CB2-J-000's opening and middle (MC2-S-041), the training and the grading: the per-move table has 45 values a move
# (index, phase, 35 signals, 8 cells)
$(call X,rank_mc2s): src/rank_mc2s.c src/rank_mmg.c src/rank_nn.c src/rank_train.c src/rank_play.h src/platform.h src/phase_rule.h src/phases.h | $(BIN)
	$(CC) $(CFLAGS) $(SAME) -DDUMP_STRIDE='(2+35+8)' -o $@ $< $(LDFLAGS) -lm -lpthread

# CB2-J-000's endgame (MS5-S-0QW): the training and the grading
$(call X,rank_hp): src/rank_hp.c src/phases.h | $(BIN)
	$(CC) $(SAME) -std=gnu17 -o $@ $< $(LDFLAGS) -lm -lpthread

$(call X,rc5-s-0qw): models/RC5-S-0QW/grade.c src/common.h src/platform.h | $(BIN)
$(call X,ms7-s-0qp): models/MS7-S-0QP/grade.c src/common.h src/platform.h | $(BIN)
$(call X,cb2-j-000): models/CB2-J-000/grade.c src/common.h src/platform.h | $(BIN)
$(call X,goranks): src/goranks.c src/common.h src/platform.h | $(BIN)
$(call X,$(GRADERS) $(FRONT)):
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS) -lm

test: all
	sh tests/check.sh $(BIN)

clean:
	rm -rf $(BIN) build

.PHONY: all test clean
