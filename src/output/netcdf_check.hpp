#pragma once

// C/C++
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// base
#include <configure.h>

#ifdef NETCDFOUTPUT
#include <netcdf.h>

namespace snap {

// Every netCDF-C call of the per-block writers goes through here: a failed call
// throws, naming the call, where it failed (`where`, only built on failure) and
// the netCDF reason, instead of leaving a corrupt file behind a clean exit
// (#429).
#define SNAP_NETCDF_CHECK(call, where)                                        \
  do {                                                                        \
    int status__ = (call);                                                    \
    if (status__ != NC_NOERR) {                                               \
      throw std::runtime_error(std::string(#call) + " failed on " + (where) + \
                               ": " + nc_strerror(status__));                 \
    }                                                                         \
  } while (false)

// "<file>" and, for a variable, ", variable '<name>'": the place of a failure
inline std::string nc_where(int f, int v) {
  std::string where = "netcdf id " + std::to_string(f);
  size_t len = 0;
  if (nc_inq_path(f, &len, nullptr) == NC_NOERR) {
    std::vector<char> path(len + 1, '\0');
    if (nc_inq_path(f, nullptr, path.data()) == NC_NOERR) where = path.data();
  }
  char name[NC_MAX_NAME + 1];
  if (v == NC_GLOBAL) return where + ", global attributes";
  if (nc_inq_varname(f, v, name) == NC_NOERR)
    return where + ", variable '" + name + "'";
  return where + ", variable id " + std::to_string(v);
}

inline void put_text(int f, int v, char const* key, std::string const& text) {
  SNAP_NETCDF_CHECK(nc_put_att_text(f, v, key, text.size(), text.c_str()),
                    nc_where(f, v) + ", attribute '" + key + "'");
}

// closes the file when a failed call throws, so the error does not leak it
struct OpenFile {
  int id = -1;
  ~OpenFile() {
    if (id >= 0) nc_close(id);
  }
  int release() { return std::exchange(id, -1); }
};

}  // namespace snap
#endif  // NETCDFOUTPUT
