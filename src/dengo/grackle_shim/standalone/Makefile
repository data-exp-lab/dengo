# dengo-grackle: a libgrackle replacement backed by dengo.
#   make && make check && make install PREFIX=/where/you/want/it
CXX    ?= g++
CC     ?= cc
AR     ?= ar
OPT    ?= -O3
PREFIX ?= $(CURDIR)/install
# Serial by default, like Grackle: with an MPI host code, OpenMP would start
# one thread per core in every rank. OPENMP=1 turns it on.
OPENMP ?= 0

FLAGS = $(OPT) -fno-math-errno -fPIC -std=c++11 -DDENGO_QUIET -Iinclude -Isrc
ifeq ($(OPENMP),1)
OMP = -fopenmp
endif

# The solver core is called once per cell from inside the C API's parallel
# loop, so it is never itself compiled with OpenMP.
CORE = primordial_solver BE_chem_solve primordial_grackle_tables
API  = primordial_c_api grackle_shim
OBJ  = $(CORE:%=build/%.o) $(API:%=build/%.o)

all: lib/libgrackle.so lib/libgrackle.a

$(API:%=build/%.o): EXTRA = $(OMP)

build/%.o: src/%.C $(wildcard src/*.h include/*.h)
	@mkdir -p build
	$(CXX) -x c++ -c $(FLAGS) $(EXTRA) $< -o $@

lib/libgrackle.so: $(OBJ)
	@mkdir -p lib
	$(CXX) -shared -Wl,-soname,libgrackle.so -o $@ $(OBJ) $(OMP) -lm

lib/libgrackle.a: $(OBJ)
	@mkdir -p lib
	rm -f $@
	$(AR) rcs $@ $(OBJ)

check: lib/libgrackle.so
	$(CC) -Iinclude check.c -o build/check -Llib -lgrackle -lm -Wl,-rpath,$(CURDIR)/lib
	./build/check

install: all
	mkdir -p $(PREFIX)/include $(PREFIX)/lib
	cp include/*.h $(PREFIX)/include/
	cp lib/libgrackle.so lib/libgrackle.a $(PREFIX)/lib/

clean:
	rm -rf build lib

.PHONY: all check install clean
