{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  packages = [ pkgs.gcc ];   # torch.compile (inductor) needs a C compiler
  shellHook = ''
    export CC=/home/afterlight/maigen/tools/cc-quiet   # gcc -w: no wall of harmless _POSIX_C_SOURCE warnings
    export TRITON_LIBCUDA_PATH=/run/opengl-driver/lib
    export PATH="/home/afterlight/maigen/.venv/bin:$PATH"
    export SSL_CERT_FILE="/etc/ssl/certs/ca-certificates.crt"
    export LD_LIBRARY_PATH="/run/opengl-driver/lib:$LD_LIBRARY_PATH"
  '';
}
