/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved.
 *
 * This file is part of IOWarp Core.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 *    contributors may be used to endorse or promote products derived from
 *    this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

/**
 * `clio-run federation` (issue #270): tell the main runtime about federated
 * runtimes -- separate runtimes it does not manage -- so tasks whose
 * PoolQuery carries a federation id are sent to them.
 *
 *   clio-run federation add --fed-name N [--fed-id I] [--fed-addr A]
 *                           [--fed-port P] [--main-addr A] [--main-port P]
 *   clio-run federation rm --fed-name N [--main-addr A] [--main-port P]
 *   clio-run federation edit --fed-name N [--new-addr A] [--new-port P]
 *                            [--main-addr A] [--main-port P]
 *   clio-run federation list [--main-addr A] [--main-port P]
 *
 * `register` is an alias of add, `remove` of rm.
 */

#include <cstdlib>
#include <iostream>
#include <string>

#include <clio_ctp/introspect/system_info.h>
#include <clio_runtime/admin/admin_client.h>
#include <clio_runtime/clio_runtime.h>

#include "clio_run_commands.h"

namespace {

/** Print usage for `clio-run federation`. */
void PrintFederationUsage() {
  std::cout
      << "Usage: clio-run federation <add|rm|edit|list> [options]\n"
         "  A federation is a separate clio runtime this one does not manage.\n"
         "  Tasks whose PoolQuery carries its id (PoolQuery::Federated) are\n"
         "  sent to its name node and their results come back here.\n"
         "\n"
         "  add       Remember a federation (alias: register):\n"
         "    --fed-name <name>   Name to remember it by (required)\n"
         "    --fed-id <id>       Id tasks carry (default: next free, from 1)\n"
         "    --fed-addr <addr>   Name node address (default: this machine)\n"
         "    --fed-port <port>   Name node port (default: the main runtime's)\n"
         "  rm        Forget a federation (alias: remove); tasks in flight\n"
         "            to it fail:\n"
         "    --fed-name <name>   Federation to forget (required)\n"
         "  edit      Change where a federation is reached:\n"
         "    --fed-name <name>   Federation to change (required)\n"
         "    --new-addr <addr>   New name node address\n"
         "    --new-port <port>   New name node port\n"
         "  list      Show the federations the main runtime knows\n"
         "  Registrations are kept in the main runtime's pool log and come\n"
         "  back after a restart (not after `start --fresh`).\n"
         "\n"
         "  Every subcommand also takes:\n"
         "    --main-addr <addr>  Main runtime address (default: as `start`)\n"
         "    --main-port <port>  Main runtime port (default: as `start`)\n";
}

/** Parsed `clio-run federation` options. */
struct FederationArgs {
  std::string fed_name;
  std::string fed_addr;
  std::string new_addr;
  std::string main_addr;
  clio::run::u32 fed_port = 0;
  clio::run::u32 new_port = 0;
  clio::run::u32 fed_id = clio::run::kNullFederationId;
  clio::run::u32 main_port = 0;
  bool help = false;
  std::string error;
};

/**
 * Parse an unsigned option value.
 * @param s text
 * @param out receives the value
 * @return true if @p s is a whole non-negative number that fits in u32
 */
bool ParseU32(const std::string &s, clio::run::u32 *out) {
  if (s.empty()) return false;
  char *end = nullptr;
  unsigned long v = std::strtoul(s.c_str(), &end, 10);
  if (end == nullptr || *end != '\0' || v > 0xffffffffUL || s[0] == '-') {
    return false;
  }
  *out = static_cast<clio::run::u32>(v);
  return true;
}

FederationArgs ParseFederationArgs(int argc, char **argv) {
  FederationArgs args;
  for (int i = 0; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      args.help = true;
      continue;
    }
    if (i + 1 >= argc) {
      args.error = "missing value for " + a;
      return args;
    }
    const std::string v = argv[++i];
    bool ok = true;
    if (a == "--fed-name") {
      args.fed_name = v;
    } else if (a == "--fed-addr") {
      args.fed_addr = v;
    } else if (a == "--fed-port") {
      ok = ParseU32(v, &args.fed_port);
    } else if (a == "--fed-id") {
      ok = ParseU32(v, &args.fed_id);
    } else if (a == "--new-addr") {
      args.new_addr = v;
    } else if (a == "--new-port") {
      ok = ParseU32(v, &args.new_port);
    } else if (a == "--main-addr") {
      args.main_addr = v;
    } else if (a == "--main-port") {
      ok = ParseU32(v, &args.main_port);
    } else {
      args.error = "unknown option " + a;
      return args;
    }
    if (!ok) {
      args.error = "bad number for " + a + ": " + v;
      return args;
    }
  }
  return args;
}

// RAII: close the client connection on every return path so the CLI exits.
struct ClientFinalizeGuard {
  ~ClientFinalizeGuard() {
    auto *mgr = CLIO_RUNTIME_MANAGER;
    if (mgr != nullptr) {
      mgr->ClientFinalize();
    }
  }
};

/**
 * Connect to the main runtime as a client. --main-addr / --main-port map to
 * CLIO_SERVER_ADDR / CLIO_PORT, the same knobs `clio-run start` reads.
 */
bool ConnectMain(const FederationArgs &args) {
  if (!args.main_addr.empty()) {
    ctp::SystemInfo::Setenv("CLIO_SERVER_ADDR", args.main_addr, 1);
  }
  if (args.main_port != 0) {
    ctp::SystemInfo::Setenv("CLIO_PORT", std::to_string(args.main_port), 1);
  }
  if (!clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false)) {
    std::cerr << "federation: cannot reach the main runtime\n";
    return false;
  }
  return true;
}

void PrintEntry(const char *verb, clio::run::u32 id, const std::string &name,
                const std::string &addr, clio::run::u32 port) {
  std::cout << verb << " federation '" << name << "' id=" << id << " at "
            << addr << ":" << port << "\n";
}

}  // namespace

int Federation(int argc, char **argv) {
  if (argc < 1) {
    PrintFederationUsage();
    return 1;
  }
  // register/remove are the long spellings of add/rm.
  std::string sub = argv[0];
  if (sub == "register") sub = "add";
  if (sub == "remove") sub = "rm";
  if (sub == "--help" || sub == "-h") {
    PrintFederationUsage();
    return 0;
  }
  FederationArgs args = ParseFederationArgs(argc - 1, argv + 1);
  if (args.help) {
    PrintFederationUsage();
    return 0;
  }
  if (!args.error.empty()) {
    std::cerr << "federation " << sub << ": " << args.error << "\n";
    PrintFederationUsage();
    return 1;
  }
  if (sub != "add" && sub != "rm" && sub != "edit" && sub != "list") {
    std::cerr << "Unknown federation subcommand: " << sub << "\n";
    PrintFederationUsage();
    return 1;
  }
  if (sub != "list" && args.fed_name.empty()) {
    std::cerr << "federation " << sub << ": --fed-name is required\n";
    return 1;
  }
  if (sub == "edit" && args.new_addr.empty() && args.new_port == 0) {
    std::cerr << "federation edit: give --new-addr and/or --new-port\n";
    return 1;
  }

  if (!ConnectMain(args)) return 1;
  ClientFinalizeGuard finalize;
  auto *admin = CLIO_ADMIN;
  if (admin == nullptr) {
    std::cerr << "federation: no admin client\n";
    return 1;
  }
  const auto local = clio::run::PoolQuery::Local();

  if (sub == "add") {
    auto task = admin->AsyncRegisterFederation(local, args.fed_name,
                                               args.fed_addr, args.fed_port,
                                               args.fed_id);
    task.Wait();
    if (task->GetReturnCode() != 0) {
      std::cerr << "federation add: " << task->error_message_.str() << "\n";
      return 1;
    }
    PrintEntry("Added", task->out_id_, args.fed_name, task->out_addr_.str(),
               task->out_port_);
    return 0;
  }
  if (sub == "rm") {
    auto task = admin->AsyncRemoveFederation(local, args.fed_name);
    task.Wait();
    if (task->GetReturnCode() != 0) {
      std::cerr << "federation rm: " << task->error_message_.str() << "\n";
      return 1;
    }
    PrintEntry("Removed", task->out_id_, args.fed_name, task->out_addr_.str(),
               task->out_port_);
    return 0;
  }
  if (sub == "edit") {
    auto task = admin->AsyncEditFederation(local, args.fed_name, args.new_addr,
                                           args.new_port);
    task.Wait();
    if (task->GetReturnCode() != 0) {
      std::cerr << "federation edit: " << task->error_message_.str() << "\n";
      return 1;
    }
    PrintEntry("Updated", task->out_id_, args.fed_name, task->out_addr_.str(),
               task->out_port_);
    return 0;
  }

  auto task = admin->AsyncListFederations(local);
  task.Wait();
  if (task->GetReturnCode() != 0) {
    std::cerr << "federation list: failed (rc=" << task->GetReturnCode()
              << ")\n";
    return 1;
  }
  if (task->fed_ids_.empty()) {
    std::cout << "No federations registered\n";
    return 0;
  }
  std::cout << "ID\tNAME\tADDRESS\tSTATE\n";
  for (size_t i = 0; i < task->fed_ids_.size(); ++i) {
    std::cout << task->fed_ids_[i] << "\t" << task->fed_names_[i] << "\t"
              << task->fed_addrs_[i] << ":" << task->fed_ports_[i] << "\t"
              << (i < task->fed_alive_.size() && task->fed_alive_[i] == 0
                      ? "dead"
                      : "alive")
              << "\n";
  }
  return 0;
}
