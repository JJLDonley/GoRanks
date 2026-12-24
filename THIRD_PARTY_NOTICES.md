# Third-party notices

## In this repository

**yyjson** 0.10.0 (`third_party/yyjson/`), the JSON reader and writer. MIT License, Copyright (c) 2020 YaoYuan.
The licence text is in `third_party/yyjson/LICENSE`.

## Linked into the built programs

The programs are linked statically, so a built `bin/` contains code of these libraries:

| library | used for | licence |
|---|---|---|
| zlib | reading and writing `.gz` | zlib License |
| liblzma (XZ Utils) | reading `.grpk` | 0BSD (older versions: public domain) |
| GNU libiconv (Windows builds only) | reading game records in older text encodings | LGPL-2.1-or-later |
| the C runtime: glibc (Linux), mingw-w64 and winpthreads (Windows) | | LGPL-2.1-or-later with exceptions (glibc); ZPL, MIT, BSD (mingw-w64) |

The LGPL libraries can be replaced: every program is rebuilt from this repository's source with `make`, against any
version of them.

## Not included

KataGo and its networks are not part of this repository or of its packages. Get them from
https://github.com/lightvector/KataGo and https://katagotraining.org.
