# make         build build/native/subgraph_split (command-line split search) and
#              build/native/libsubgraphboost.so (the library the Python code loads)
# make clean   remove build/
#
# WITH_GASTON=0 builds without GASTON (gSpan enumeration only).

CXX      ?= c++
CXXSTD   := -std=c++17
WARNINGS := -Wall -Wextra -Wpedantic -Wno-deprecated
OPT      ?= -O3
WITH_GASTON ?= 1
CXXFLAGS ?= $(OPT) $(CXXSTD) $(WARNINGS) -fPIC
# Fused multiply-adds change gains in the last bit, and with them ties and
# pruning, so this flag is kept even when CXXFLAGS is given.
override CXXFLAGS += -ffp-contract=off
BUILD    ?= build/native
OBJDIR   := $(BUILD)/obj

SEARCH   := $(BUILD)/subgraph_split
LIBRARY  := $(BUILD)/libsubgraphboost.so

# vendor/gspan holds the unmodified gSpan sources; GASTON is downloaded (see
# below).  The modifications to both are applied under build/ from patches/.
GSPAN_PATCH := patches/gspan-access.patch
GSPAN_DIR   := $(BUILD)/vendor/gspan
GSPAN_STAMP := $(GSPAN_DIR)/.patched
GSPAN_OBJ   := $(OBJDIR)/vendor/gspan/gspan.o
INCLUDES    := -Iinclude -isystem $(GSPAN_DIR)

ifeq ($(WITH_GASTON),1)
GASTON_PATCH := patches/gaston-split-search.patch
GASTON_DIR   := $(BUILD)/vendor/gaston
GASTON_STAMP := $(GASTON_DIR)/.patched
GASTON_NAMES := closeleg.cpp database.cpp globals.cpp graphstate.cpp legoccurrence.cpp \
                path.cpp patterngraph.cpp patterntree.cpp
GASTON_OBJ   := $(addprefix $(OBJDIR)/vendor/gaston/,$(GASTON_NAMES:.cpp=.o))
INCLUDES     += -isystem $(GASTON_DIR) -DSUBGRAPHBOOST_WITH_GASTON
GASTON_SRC   := src/gaston/gaston_enumerator.cpp
endif

CORE_SRC := $(wildcard src/core/*.cpp) $(wildcard src/gspan/*.cpp) $(wildcard src/io/*.cpp) \
            src/cli/options.cpp src/session/session.cpp $(GASTON_SRC)
SEARCH_OBJ  := $(patsubst %.cpp,$(OBJDIR)/%.o,$(CORE_SRC) src/cli/main.cpp) $(GSPAN_OBJ) $(GASTON_OBJ)
LIBRARY_OBJ := $(patsubst %.cpp,$(OBJDIR)/%.o,$(CORE_SRC) src/session/c_api.cpp) $(GSPAN_OBJ) $(GASTON_OBJ)

SHARED_FLAG := -shared
ifeq ($(shell uname -s),Darwin)
SHARED_FLAG := -dynamiclib
endif

.PHONY: all clean FORCE
all: $(SEARCH) $(LIBRARY)

# The compiler and flags of the last build, WITH_GASTON included; a change
# rebuilds every object, so switching WITH_GASTON needs no make clean.
CONFIG      := $(OBJDIR)/config
CONFIG_TEXT := $(CXX) $(CXXFLAGS) $(INCLUDES) $(OPT)
$(CONFIG): FORCE
	@mkdir -p $(dir $@)
	@echo '$(CONFIG_TEXT)' | cmp -s - $@ || echo '$(CONFIG_TEXT)' > $@

$(GSPAN_STAMP): vendor/gspan/gspan.cpp vendor/gspan/gspan.h $(GSPAN_PATCH)
	@mkdir -p $(GSPAN_DIR)
	cp vendor/gspan/gspan.cpp vendor/gspan/gspan.h $(GSPAN_DIR)/
	cd $(GSPAN_DIR) && patch -s -p1 < $(abspath $(GSPAN_PATCH))
	@touch $@

# GASTON is not redistributed here: the official archive is downloaded once,
# checked against its SHA-256 digest, unpacked under build/ and patched.  Set
# GASTON_ARCHIVE to a local copy of gaston-1.1.tar.gz to build offline.
GASTON_URL    := https://liacs.leidenuniv.nl/~nijssensgr/gaston/gaston-1.1.tar.gz
GASTON_SHA256 := 0b4ca3b1ec8224bbfb31519361f00fc1c4ca85a6819d446ff40d5d9d57cf9612
GASTON_ARCHIVE ?= build/download/gaston-1.1.tar.gz
SHA256SUM := $(shell command -v sha256sum >/dev/null 2>&1 && echo sha256sum || echo "shasum -a 256")

build/download/gaston-1.1.tar.gz:
	@mkdir -p $(dir $@)
	curl -fsSL --retry 3 -o $@.part $(GASTON_URL)
	mv $@.part $@

$(GASTON_STAMP): $(GASTON_ARCHIVE) $(GASTON_PATCH)
	echo "$(GASTON_SHA256)  $(GASTON_ARCHIVE)" | $(SHA256SUM) -c -
	rm -rf $(GASTON_DIR) $(BUILD)/vendor/gaston-1.1
	@mkdir -p $(BUILD)/vendor
	tar -xzf $(GASTON_ARCHIVE) -C $(BUILD)/vendor
	mv $(BUILD)/vendor/gaston-1.1 $(GASTON_DIR)
	cd $(BUILD)/vendor && patch -s -p1 < $(abspath $(GASTON_PATCH))
	@touch $@

$(OBJDIR)/src/%.o: src/%.cpp $(GSPAN_STAMP) $(GASTON_STAMP) $(CONFIG)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -MMD -MP -c $< -o $@

$(GSPAN_OBJ): $(GSPAN_STAMP) $(CONFIG)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -MMD -MP -c $(GSPAN_DIR)/gspan.cpp -o $@

ifeq ($(WITH_GASTON),1)
$(GASTON_OBJ): $(OBJDIR)/vendor/gaston/%.o: $(GASTON_STAMP) $(CONFIG)
	@mkdir -p $(dir $@)
	$(CXX) $(OPT) -std=gnu++14 -fpermissive -w -fPIC -I$(GASTON_DIR) -MMD -MP -c $(GASTON_DIR)/$*.cpp -o $@
endif

$(SEARCH): $(SEARCH_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@

$(LIBRARY): $(LIBRARY_OBJ)
	$(CXX) $(CXXFLAGS) $(SHARED_FLAG) $^ -o $@

clean:
	rm -rf build

-include $(shell find $(OBJDIR) -name '*.d' 2>/dev/null)
