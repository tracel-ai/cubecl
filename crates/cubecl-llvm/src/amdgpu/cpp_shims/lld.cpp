// C bindings for the LLD ELF driver.

#include <cstddef>
#include <lld/Common/CommonLinkerContext.h>
#include <lld/Common/Driver.h>
#include <llvm/ADT/ArrayRef.h>
#include <llvm/Support/raw_ostream.h>

LLD_HAS_DRIVER(elf)

extern "C" bool cubecl_lld_elf_link(const char *const *argv, size_t argc) {
  bool linked =
      lld::elf::link(llvm::ArrayRef<const char *>(argv, argc), llvm::nulls(),
                     llvm::errs(), /*exitEarly=*/false,
                     /*disableOutput=*/false);
  // `lld::lldMain` frees the linker's context after each link; calling the
  // driver directly bypasses it, so each link would otherwise leave one
  // behind. It returns at once when the driver already freed its own.
  lld::CommonLinkerContext::destroy();
  return linked;
}
