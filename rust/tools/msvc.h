/* The `mupdf` crate 0.8 names this type, and Microsoft's C headers do not define it for C:
   https://github.com/messense/mupdf-rs/issues/284. In C++ they define it as here. */
typedef double max_align_t;
