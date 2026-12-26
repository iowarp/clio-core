/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

/**
 * Federation end-to-end test (issue #270).
 *
 * Three isolated runtimes on this host stand in for three nodes: MAIN (the
 * user's runtime), FED_B and FED_C (runtimes MAIN does not manage). Each
 * composes the fed_test pool at the same id. MAIN registers FED_B as a
 * federation with `clio-run federation register`; an Echo routed with
 * PoolQuery::Federated(id) must execute on FED_B (its reply names FED_B's
 * port) and come back to the client of MAIN. `federation edit` then points
 * the same federation at FED_C, and the next Echo must run there.
 *
 * The same flow runs across two real nodes by registering the other node's
 * address with --fed-addr (see the ares federation runner).
 */

#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <clio_runtime/clio_runtime.h>
#include <clio_runtime/fed_test/fed_test_client.h>
#include <clio_runtime/ipc/ipc_run2run.h>

#include "runtime_server.h"
#include "simple_test.h"

namespace fs = std::filesystem;

namespace {

/** Run `clio_run <args...>` with a timeout; returns its exit code. Its
 *  stdout goes to @p out_path when given, else to /dev/null. */
int RunCliTimed(const std::vector<std::string> &args, int timeout_sec,
                const std::string &out_path = "") {
  std::vector<std::string> full;
  full.push_back(CLIO_RUN_EXE);
  full.insert(full.end(), args.begin(), args.end());
  std::vector<char *> argv;
  for (auto &a : full) argv.push_back(a.data());
  argv.push_back(nullptr);
  pid_t pid = fork();
  if (pid < 0) return -1;
  if (pid == 0) {
    int n = open("/dev/null", O_WRONLY);
    if (n >= 0) {
      dup2(n, 1);
      dup2(n, 2);
      close(n);
    }
    if (!out_path.empty()) {
      int o = open(out_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
      if (o >= 0) {
        dup2(o, 1);
        close(o);
      }
    }
    execv(argv[0], argv.data());
    _exit(127);
  }
  auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
  int status = 0;
  while (true) {
    pid_t r = waitpid(pid, &status, WNOHANG);
    if (r == pid) return WIFEXITED(status) ? WEXITSTATUS(status) : -2;
    if (std::chrono::steady_clock::now() >= deadline) {
      kill(pid, SIGKILL);
      waitpid(pid, &status, 0);
      return -3;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

void SetEnvStr(const char *k, const std::string &v) {
  setenv(k, v.c_str(), 1);
}

/** Start a runtime on @p port and compose the fed_test pool on it. */
bool StartRuntimeWithPool(clio::run::test::RuntimeServer &server,
                          unsigned port, const fs::path &compose,
                          const fs::path &log) {
  SetEnvStr("CLIO_TEST_SERVER_LOG", log.string());
  if (!server.Start(port) || !server.WaitForReady()) return false;
  SetEnvStr("CLIO_PORT", std::to_string(port));
  return RunCliTimed({"compose", "start", compose.string()}, 60) == 0;
}

/** Echo through @p query and wait at most @p timeout_s for the reply. */
template <typename FutureT>
bool WaitFor(FutureT &f, double timeout_s) {
  return f.Wait(timeout_s);
}

}  // namespace

TEST_CASE("PoolQuery federation id round-trips", "[cli][federation][query]") {
  using clio::run::PoolQuery;
  PoolQuery q = PoolQuery::Federated(7);
  REQUIRE(q.IsFederated());
  REQUIRE(q.GetFederationId() == 7u);
  REQUIRE(q.IsLocalMode());
  REQUIRE(q.ToString() == "fed:7:local");

  PoolQuery p = PoolQuery::FromString("fed:3:direct_hash:42");
  REQUIRE(p.GetFederationId() == 3u);
  REQUIRE(p.IsDirectHashMode());
  REQUIRE(p.GetHash() == 42u);
  REQUIRE(PoolQuery::FromString(p.ToString()).GetFederationId() == 3u);

  REQUIRE_FALSE(PoolQuery::Local().IsFederated());
  REQUIRE_FALSE(PoolQuery::FromString("local").IsFederated());
}

TEST_CASE("Federation - task runs on a federated runtime and returns",
          "[cli][federation]") {
  // Each runtime binds P (peer), P+1, P+3 (control) and tier ports, so space
  // them well apart.
  constexpr unsigned kMainPort = 10750;
  constexpr unsigned kFedBPort = 10760;
  constexpr unsigned kFedCPort = 10770;
  constexpr clio::run::FederationId kFedId = 7;
  const clio::run::PoolId kPoolId(721, 0);

  const fs::path work = fs::temp_directory_path() / "federation_test";
  fs::remove_all(work);
  fs::create_directories(work);

  // The same fed_test pool on every runtime: the sender needs the module to
  // serialize the request and load the reply; the federation runs it.
  const fs::path compose = work / "fed_compose.yaml";
  {
    std::ofstream f(compose);
    f << "compose:\n"
         "  - mod_name: clio_fed_test\n"
         "    pool_name: \"fed_test_pool\"\n"
         "    pool_query: local\n"
         "    pool_id: \"721.0\"\n";
  }

  setenv("CLIO_WAIT_SERVER", "20", 1);
  setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  // Federation liveness: probe every 500 ms, declare dead after 6 s silent.
  constexpr double kSilenceSec = 6.0;
  setenv("CLIO_FEDERATION_PROBE_MS", "500", 1);
  setenv("CLIO_FEDERATION_SILENCE_S", "6", 1);

  clio::run::test::RuntimeServer main_server;
  clio::run::test::RuntimeServer fed_b;
  clio::run::test::RuntimeServer fed_c;
  REQUIRE(StartRuntimeWithPool(main_server, kMainPort, compose,
                               work / "main_runtime.log"));
  REQUIRE(StartRuntimeWithPool(fed_b, kFedBPort, compose,
                               work / "fed_b_runtime.log"));
  REQUIRE(StartRuntimeWithPool(fed_c, kFedCPort, compose,
                               work / "fed_c_runtime.log"));

  // Register FED_B on MAIN. No --fed-addr: same machine.
  REQUIRE(RunCliTimed({"federation", "register", "--main-port",
                       std::to_string(kMainPort), "--fed-name", "node2",
                       "--fed-id", std::to_string(kFedId), "--fed-port",
                       std::to_string(kFedBPort)},
                      60) == 0);
  // A second registration under the same name is refused.
  REQUIRE(RunCliTimed({"federation", "register", "--main-port",
                       std::to_string(kMainPort), "--fed-name", "node2",
                       "--fed-port", std::to_string(kFedCPort)},
                      60) != 0);
  REQUIRE(RunCliTimed({"federation", "list", "--main-port",
                       std::to_string(kMainPort)},
                      60) == 0);

  // Client of MAIN.
  SetEnvStr("CLIO_PORT", std::to_string(kMainPort));
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  clio::run::fed_test::Client echo(kPoolId);

  // Baseline: a plain Local echo runs on MAIN itself.
  {
    auto f = echo.AsyncEcho(clio::run::PoolQuery::Local(), "local");
    REQUIRE(WaitFor(f, 30));
    REQUIRE(f->GetReturnCode() == 0);
    REQUIRE(f->exec_port_ == kMainPort);
  }

  // Federated: runs on FED_B, result comes back to MAIN's client.
  for (int i = 0; i < 16; ++i) {
    const std::string msg = "hello " + std::to_string(i);
    auto f = echo.AsyncEcho(clio::run::PoolQuery::Federated(kFedId), msg);
    REQUIRE(WaitFor(f, 30));
    REQUIRE(f->GetReturnCode() == 0);
    REQUIRE(f->exec_port_ == kFedBPort);
    REQUIRE(f->reply_.str().rfind(msg, 0) == 0);
  }

  // Many in flight at once.
  {
    std::vector<clio::run::Future<clio::run::fed_test::EchoTask>> fs_;
    for (int i = 0; i < 64; ++i) {
      fs_.push_back(echo.AsyncEcho(clio::run::PoolQuery::Federated(kFedId),
                                   "burst " + std::to_string(i)));
    }
    for (auto &f : fs_) {
      REQUIRE(WaitFor(f, 30));
      REQUIRE(f->GetReturnCode() == 0);
      REQUIRE(f->exec_port_ == kFedBPort);
    }
  }

  // An unregistered federation id fails the task instead of hanging it.
  {
    auto f = echo.AsyncEcho(clio::run::PoolQuery::Federated(99), "nobody");
    REQUIRE(WaitFor(f, 30));
    REQUIRE(static_cast<int>(f->GetReturnCode()) ==
            clio::run::kFederationUnknownRc);
  }

  // `federation edit` moves the federation to FED_C.
  REQUIRE(RunCliTimed({"federation", "edit", "--main-port",
                       std::to_string(kMainPort), "--fed-name", "node2",
                       "--new-port", std::to_string(kFedCPort)},
                      60) == 0);
  {
    auto f = echo.AsyncEcho(clio::run::PoolQuery::Federated(kFedId), "moved");
    REQUIRE(WaitFor(f, 30));
    REQUIRE(f->GetReturnCode() == 0);
    REQUIRE(f->exec_port_ == kFedCPort);
  }
  using Clock = std::chrono::steady_clock;
  auto secs_since = [](Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
  };
  auto kill_runtime = [](clio::run::test::RuntimeServer &server) {
    if (server.Pid() > 0) kill(server.Pid(), SIGKILL);
    server.Stop();  // reap
  };
  // Echo until the federation answers again (probes revive it).
  auto wait_alive = [&](double timeout_s) {
    auto t0 = Clock::now();
    while (secs_since(t0) < timeout_s) {
      auto f = echo.AsyncEcho(clio::run::PoolQuery::Federated(kFedId), "up?");
      if (f.Wait(10) && f->GetReturnCode() == 0) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    return false;
  };
  // The STATE column `federation list` prints for kFedId.
  auto list_state = [&]() -> std::string {
    const std::string out = (work / "list.txt").string();
    if (RunCliTimed({"federation", "list", "--main-port",
                     std::to_string(kMainPort)},
                    60, out) != 0) {
      return "list failed";
    }
    std::ifstream in(out);
    std::string line;
    const std::string prefix = std::to_string(kFedId) + "\t";
    while (std::getline(in, line)) {
      if (line.rfind(prefix, 0) == 0) {
        return line.substr(line.rfind('\t') + 1);
      }
    }
    return "missing";
  };
  REQUIRE(list_state() == "alive");
  // Let the probes to FED_C settle (they record its incarnation).
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));

  // --- Restart: FED_C is killed and restarted while a task is in flight.
  // Its new incarnation (seen in the first probe answer) fails the task
  // well before the silence timeout.
  {
    auto f = echo.AsyncEcho(clio::run::PoolQuery::Federated(kFedId), "slow",
                            60000);
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    auto t0 = Clock::now();
    kill_runtime(fed_c);
    REQUIRE(StartRuntimeWithPool(fed_c, kFedCPort, compose,
                                 work / "fed_c_runtime2.log"));
    REQUIRE(WaitFor(f, 30));
    const double took = secs_since(t0);
    HIPRINT("restart: in-flight task failed after {} s (silence {} s)", took,
            kSilenceSec);
    REQUIRE(static_cast<int>(f->GetReturnCode()) ==
            clio::run::kFederationDeadRc);
    REQUIRE(took < kSilenceSec);
    REQUIRE(wait_alive(15));
  }

  // --- Death: FED_C is killed for good. After the silence timeout the
  // in-flight task fails, the federation is held dead and new tasks fail
  // fast instead of hanging.
  {
    auto f = echo.AsyncEcho(clio::run::PoolQuery::Federated(kFedId), "slow",
                            60000);
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    auto t0 = Clock::now();
    kill_runtime(fed_c);
    REQUIRE(WaitFor(f, kSilenceSec + 20));
    const double took = secs_since(t0);
    HIPRINT("death: in-flight task failed after {} s", took);
    REQUIRE(static_cast<int>(f->GetReturnCode()) ==
            clio::run::kFederationDeadRc);

    auto t1 = Clock::now();
    auto g = echo.AsyncEcho(clio::run::PoolQuery::Federated(kFedId), "dead?");
    REQUIRE(WaitFor(g, 10));
    REQUIRE(static_cast<int>(g->GetReturnCode()) ==
            clio::run::kFederationDeadRc);
    REQUIRE(secs_since(t1) < 2.0);
    REQUIRE(list_state() == "dead");
  }

  // --- Recovery: FED_C comes back; the next probe answer revives it.
  REQUIRE(StartRuntimeWithPool(fed_c, kFedCPort, compose,
                               work / "fed_c_runtime3.log"));
  REQUIRE(wait_alive(20));
  REQUIRE(list_state() == "alive");

  // Editing an unknown federation fails.
  REQUIRE(RunCliTimed({"federation", "edit", "--main-port",
                       std::to_string(kMainPort), "--fed-name", "nope",
                       "--new-port", "1"},
                      60) != 0);

  // Teardown.
  for (unsigned port : {kFedCPort, kFedBPort, kMainPort}) {
    SetEnvStr("CLIO_PORT", std::to_string(port));
    RunCliTimed({"stop", "--grace-period", "2000"}, 60);
  }
  for (int i = 0; i < 200 && (main_server.IsRunning() || fed_b.IsRunning() ||
                              fed_c.IsRunning());
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  fed_c.Stop();
  fed_b.Stop();
  main_server.Stop();
  fs::remove_all(work);
}

namespace {

/** How long the runtimes of the tests below hold a request for a pool. */
constexpr int kHeldWaitMs = 3000;

/**
 * Ask the runtime on @p far_port, through the client's own runtime, for a pool
 * that it doesn't have. The answer must be kPeerLacksPoolRc, and a pool composed
 * during the wait must still run the request (#1760).
 * @param echo client of the pool
 * @param query how to reach the other runtime
 * @param far_port its port
 * @param compose compose file with the pool
 */
void CheckHeldThenRefused(clio::run::fed_test::Client &echo,
                          const clio::run::PoolQuery &query, unsigned far_port,
                          const fs::path &compose) {
  const auto t0 = std::chrono::steady_clock::now();
  auto refused = echo.AsyncEcho(query, "no pool");
  REQUIRE(WaitFor(refused, 30));
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  HIPRINT("a request for a missing pool came back after {} ms, rc {}", ms,
          static_cast<int>(refused->GetReturnCode()));
  REQUIRE(static_cast<int>(refused->GetReturnCode()) ==
          clio::run::kPeerLacksPoolRc);
  REQUIRE(ms >= kHeldWaitMs * 0.9);

  auto held = echo.AsyncEcho(query, "late pool");
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  REQUIRE_FALSE(held.IsComplete());
  SetEnvStr("CLIO_PORT", std::to_string(far_port));
  REQUIRE(RunCliTimed({"compose", "start", compose.string()}, 60) == 0);
  REQUIRE(WaitFor(held, 30));
  REQUIRE(held->GetReturnCode() == 0);
  REQUIRE(held->exec_port_ == far_port);
}

/** Stop the runtimes on these ports and wait until they are gone. */
void StopRuntimes(
    const std::vector<std::pair<unsigned, clio::run::test::RuntimeServer *>>
        &servers) {
  for (const auto &s : servers) {
    SetEnvStr("CLIO_PORT", std::to_string(s.first));
    RunCliTimed({"stop", "--grace-period", "2000"}, 60);
  }
  for (const auto &s : servers) {
    for (int i = 0; i < 200 && s.second->IsRunning(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    s.second->Stop();
  }
}

/**
 * Write the fed_test compose file and a config with a short wait.
 * @param work directory for both
 * @param hostfile hostfile the config names; empty for none
 * @return the compose file
 */
fs::path WriteHeldConfigs(const fs::path &work, const std::string &hostfile) {
  const fs::path compose = work / "pool.yaml";
  std::ofstream(compose) << "compose:\n"
                            "  - mod_name: clio_fed_test\n"
                            "    pool_name: \"fed_test_pool\"\n"
                            "    pool_query: local\n"
                            "    pool_id: \"721.0\"\n";
  const fs::path conf = work / "server.yaml";
  std::ofstream f(conf);
  if (!hostfile.empty()) {
    f << "networking:\n  hostfile: \"" << hostfile << "\"\n";
  }
  // Several runtimes share this host: keep the dashboard's fixed port free.
  f << "viz:\n  enabled: false\n"
       "runtime:\n  num_threads: 4\n  held_request_wait_ms: "
    << kHeldWaitMs << "\n";
  f.close();
  SetEnvStr("CLIO_SERVER_CONF", conf.string());
  return compose;
}

}  // namespace

TEST_CASE("Federation - a request for a pool that never comes is refused",
          "[missing_pool][fed_refuse]") {
  constexpr unsigned kMainPort = 10800;
  constexpr unsigned kFedPort = 10810;
  constexpr clio::run::FederationId kFedId = 8;
  const fs::path work = fs::temp_directory_path() / "federation_refuse_test";
  fs::remove_all(work);
  fs::create_directories(work);
  setenv("CLIO_WAIT_SERVER", "20", 1);
  const fs::path compose = WriteHeldConfigs(work, "");

  clio::run::test::RuntimeServer fed;
  clio::run::test::RuntimeServer main_server;
  SetEnvStr("CLIO_TEST_SERVER_LOG", (work / "fed.log").string());
  REQUIRE(fed.Start(kFedPort));
  REQUIRE(fed.WaitForReady());
  REQUIRE(StartRuntimeWithPool(main_server, kMainPort, compose,
                               work / "main.log"));
  REQUIRE(RunCliTimed({"federation", "register", "--main-port",
                       std::to_string(kMainPort), "--fed-name", "nopool",
                       "--fed-id", std::to_string(kFedId), "--fed-port",
                       std::to_string(kFedPort)},
                      60) == 0);
  SetEnvStr("CLIO_PORT", std::to_string(kMainPort));
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  clio::run::fed_test::Client echo(clio::run::PoolId(721, 0));
  CheckHeldThenRefused(echo, clio::run::PoolQuery::Federated(kFedId), kFedPort,
                       compose);
  StopRuntimes({{kFedPort, &fed}, {kMainPort, &main_server}});
  fs::remove_all(work);
}

TEST_CASE("Cluster - a request for a pool that never comes is refused",
          "[missing_pool][peer_refuse]") {
  // Two nodes of one cluster on this host, told apart by port. They must not
  // bind loopback only: that makes a runtime ignore its hostfile.
  constexpr unsigned kPort0 = 10820;
  constexpr unsigned kPort1 = 10830;
  const fs::path work = fs::temp_directory_path() / "cluster_refuse_test";
  fs::remove_all(work);
  fs::create_directories(work);
  setenv("CLIO_WAIT_SERVER", "20", 1);
  const fs::path hostfile = work / "hostfile";
  std::ofstream(hostfile) << "127.0.0.1:" << kPort0 << "\n127.0.0.1:" << kPort1
                          << "\n";
  const fs::path compose = WriteHeldConfigs(work, hostfile.string());

  clio::run::test::RuntimeServer node0;
  clio::run::test::RuntimeServer node1;
  SetEnvStr("CLIO_TEST_SERVER_LOG", (work / "node1.log").string());
  REQUIRE(node1.Start(kPort1, "0.0.0.0"));
  SetEnvStr("CLIO_TEST_SERVER_LOG", (work / "node0.log").string());
  REQUIRE(node0.Start(kPort0, "0.0.0.0"));
  REQUIRE(node0.WaitForReady());
  REQUIRE(node1.WaitForReady());
  REQUIRE(RunCliTimed({"compose", "start", compose.string()}, 60) == 0);
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  clio::run::fed_test::Client echo(clio::run::PoolId(721, 0));
  CheckHeldThenRefused(echo, clio::run::PoolQuery::Physical(1), kPort1,
                       compose);
  StopRuntimes({{kPort1, &node1}, {kPort0, &node0}});
  fs::remove_all(work);
}

/** `clio_run federation list` on @p port, as text ("" if it failed). */
std::string ListFederationsText(unsigned port, const fs::path &out) {
  if (RunCliTimed({"federation", "list", "--main-port", std::to_string(port)},
                  60, out.string()) != 0) {
    return "";
  }
  std::ifstream in(out);
  return std::string(std::istreambuf_iterator<char>(in),
                     std::istreambuf_iterator<char>());
}

TEST_CASE("Federation - compose files and the journal survive a restart",
          "[federation][journal]") {
  constexpr unsigned kMainPort = 10780;
  constexpr unsigned kFedPort = 10790;
  constexpr clio::run::FederationId kFedId = 5;
  const fs::path work = fs::temp_directory_path() / "federation_journal_test";
  fs::remove_all(work);
  fs::create_directories(work);
  setenv("CLIO_WAIT_SERVER", "20", 1);
  setenv("CLIO_BIND_ADDR", "127.0.0.1", 1);
  unsetenv("CLIO_FEDERATION_PROBE_MS");
  unsetenv("CLIO_FEDERATION_SILENCE_S");

  const std::string pool =
      "  - mod_name: clio_fed_test\n"
      "    pool_name: \"fed_test_pool\"\n"
      "    pool_query: local\n"
      "    pool_id: \"721.0\"\n";
  auto write = [&](const char *name, const std::string &text) {
    const fs::path path = work / name;
    std::ofstream(path) << text;
    return path.string();
  };
  const std::string pools_only = write("pools.yaml", "compose:\n" + pool);
  const std::string fed_entry = "federations:\n"
                                "  - fed_name: jb\n"
                                "    fed_id: " + std::to_string(kFedId) +
                                "\n"
                                "    fed_port: " + std::to_string(kFedPort) +
                                "\n";
  const std::string with_feds =
      write("with_feds.yaml", "compose:\n" + pool + fed_entry);
  const std::string id_clash = write(
      "id_clash.yaml", "federations:\n  - fed_name: jb\n    fed_id: 6\n"
                       "    fed_port: " + std::to_string(kFedPort) + "\n");
  const std::string no_name =
      write("no_name.yaml", "federations:\n  - fed_id: 9\n");

  clio::run::test::RuntimeServer fed;
  REQUIRE(StartRuntimeWithPool(fed, kFedPort, pools_only,
                               work / "fed_runtime.log"));
  clio::run::test::RuntimeServer main_server;
  SetEnvStr("CLIO_TEST_SERVER_LOG", (work / "main_runtime.log").string());
  REQUIRE(main_server.Start(kMainPort));
  REQUIRE(main_server.WaitForReady());
  SetEnvStr("CLIO_PORT", std::to_string(kMainPort));
  const std::string port = std::to_string(kMainPort);
  const fs::path list_out = work / "list.txt";

  // compose start registers the federations: section.
  REQUIRE(RunCliTimed({"compose", "start", with_feds}, 60) == 0);
  std::string listed = ListFederationsText(kMainPort, list_out);
  HIPRINT("after compose:\n{}", listed);
  REQUIRE(listed.find("5\tjb\t127.0.0.1:" + std::to_string(kFedPort)) !=
          std::string::npos);
  // Composing the same federations again is fine (pools are not: they exist).
  REQUIRE(RunCliTimed({"compose", "start", write("feds_only.yaml", fed_entry)},
                      60) == 0);
  // The same name under another id is refused; so is an entry with no name.
  REQUIRE(RunCliTimed({"compose", "start", id_clash}, 60) != 0);
  REQUIRE(RunCliTimed({"compose", "start", no_name}, 60) != 0);

  auto echo_on_fed = [&]() {
    clio::run::fed_test::Client echo(clio::run::PoolId(721, 0));
    auto f = echo.AsyncEcho(clio::run::PoolQuery::Federated(kFedId), "j");
    return f.Wait(30) && f->GetReturnCode() == 0 &&
           f->exec_port_ == kFedPort;
  };

  // Crash MAIN (SIGKILL: no shutdown path runs) and start it recovering:
  // the journal brings the federation back.
  if (main_server.Pid() > 0) kill(main_server.Pid(), SIGKILL);
  main_server.Stop();
  REQUIRE(main_server.Start(kMainPort, "127.0.0.1", false, false,
                            /*recover=*/true));
  REQUIRE(main_server.WaitForReady());
  listed = ListFederationsText(kMainPort, list_out);
  HIPRINT("after recovering restart:\n{}", listed);
  REQUIRE(listed.find("5\tjb\t127.0.0.1:" + std::to_string(kFedPort)) !=
          std::string::npos);
  RunCliTimed({"compose", "start", pools_only}, 60);  // pool, if not back
  // The restored entry routes: one client for the whole test (a client is
  // initialized once per process).
  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  REQUIRE(echo_on_fed());

  // A fresh start forgets them.
  main_server.Stop();
  REQUIRE(main_server.Start(kMainPort));
  REQUIRE(main_server.WaitForReady());
  listed = ListFederationsText(kMainPort, list_out);
  REQUIRE(listed.find("No federations registered") != std::string::npos);
  main_server.Stop();

  // The runtime's own config is a compose file: its federations: section is
  // registered at start.
  SetEnvStr("CLIO_SERVER_CONF", with_feds);
  REQUIRE(main_server.Start(kMainPort));
  REQUIRE(main_server.WaitForReady());
  unsetenv("CLIO_SERVER_CONF");
  listed = ListFederationsText(kMainPort, list_out);
  HIPRINT("from the server config:\n{}", listed);
  REQUIRE(listed.find("5\tjb\t") != std::string::npos);
  main_server.Stop();
  fed.Stop();
}

TEST_CASE("Federation - across real nodes, with node failures",
          "[federation][distributed]") {
  // Multi-node variant (issue #270), run by CI/ares/run_distributed.sh. Every
  // node runs its OWN single-node runtime (no hostfile joins them); this one
  // is MAIN, the nodes in CLIO_FED_HOSTS are its federations. All runtimes
  // listen on CLIO_PORT and compose fed_test pool 721.0 beforehand.
  // CLIO_FED_NODE_CMD is a command taking "start|kill <host>" (fed_node.sh),
  // used to crash and restart federations mid-run. Skipped unless both are
  // set.
  const char *hosts_env = std::getenv("CLIO_FED_HOSTS");
  const char *node_cmd_env = std::getenv("CLIO_FED_NODE_CMD");
  if (hosts_env == nullptr || *hosts_env == '\0' || node_cmd_env == nullptr ||
      *node_cmd_env == '\0') {
    return;
  }
  std::vector<std::string> hosts;
  {
    std::string all = hosts_env, h;
    for (char c : all + ",") {
      if (c == ',') {
        if (!h.empty()) hosts.push_back(h);
        h.clear();
      } else {
        h += c;
      }
    }
  }
  REQUIRE(!hosts.empty());
  const std::string node_cmd = node_cmd_env;
  const char *port_env = std::getenv("CLIO_PORT");
  const std::string port = port_env ? port_env : "9413";
  const char *silence_env = std::getenv("CLIO_FEDERATION_SILENCE_S");
  const double silence_s =
      silence_env ? std::strtod(silence_env, nullptr) : 10.0;
  auto fed_id = [](size_t i) {
    return static_cast<clio::run::FederationId>(i + 1);
  };
  auto node = [&](const char *verb, const std::string &host) {
    const std::string c = node_cmd + " " + verb + " " + host;
    HIPRINT("$ {}", c);
    return std::system(c.c_str()) == 0;
  };
  using Clock = std::chrono::steady_clock;
  auto secs_since = [](Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
  };

  for (size_t i = 0; i < hosts.size(); ++i) {
    REQUIRE(RunCliTimed({"federation", "register", "--main-port", port,
                         "--fed-name", "fed-" + hosts[i], "--fed-id",
                         std::to_string(fed_id(i)), "--fed-addr", hosts[i],
                         "--fed-port", port},
                        60) == 0);
  }
  const fs::path list_out =
      fs::temp_directory_path() / "federation_distributed_list.txt";
  auto list_state = [&](clio::run::FederationId id) -> std::string {
    if (RunCliTimed({"federation", "list", "--main-port", port}, 60,
                    list_out.string()) != 0) {
      return "list failed";
    }
    std::ifstream in(list_out);
    std::string line;
    const std::string prefix = std::to_string(id) + "\t";
    while (std::getline(in, line)) {
      if (line.rfind(prefix, 0) == 0) {
        return line.substr(line.rfind('\t') + 1);
      }
    }
    return "missing";
  };

  REQUIRE(clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, false));
  clio::run::fed_test::Client echo(clio::run::PoolId(721, 0));
  // The host that ran a task: the reply ends "from <host>:<port> node <n>".
  auto host_of = [](const std::string &reply) {
    size_t at = reply.find(" from ");
    if (at == std::string::npos) return reply;
    std::string rest = reply.substr(at + 6);
    return rest.substr(0, rest.find(':'));
  };
  auto ran_on = [&](clio::run::FederationId id, const std::string &host,
                    double timeout_s) {
    auto f = echo.AsyncEcho(clio::run::PoolQuery::Federated(id), "ping");
    return f.Wait(timeout_s) && f->GetReturnCode() == 0 &&
           host_of(f->reply_.str()) == host;
  };
  // Until the federation answers again (its probes revive it).
  auto wait_alive = [&](size_t i, double timeout_s) {
    auto t0 = Clock::now();
    while (secs_since(t0) < timeout_s) {
      if (ran_on(fed_id(i), hosts[i], 10)) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    return false;
  };

  auto local = echo.AsyncEcho(clio::run::PoolQuery::Local(), "local");
  REQUIRE(local.Wait(30));
  REQUIRE(local->GetReturnCode() == 0);
  const std::string here = host_of(local->reply_.str());
  HIPRINT("main on {}; {} federation(s)", here, hosts.size());

  // --- Communication: each federation runs its tasks, sequentially and with
  // many in flight to all of them at once.
  for (size_t i = 0; i < hosts.size(); ++i) {
    REQUIRE(hosts[i] != here);
    for (int k = 0; k < 16; ++k) {
      REQUIRE(ran_on(fed_id(i), hosts[i], 30));
    }
  }
  {
    constexpr int kPerFed = 64;
    std::vector<std::pair<size_t, clio::run::Future<
                                      clio::run::fed_test::EchoTask>>> fs;
    for (int k = 0; k < kPerFed; ++k) {
      for (size_t i = 0; i < hosts.size(); ++i) {
        fs.emplace_back(i, echo.AsyncEcho(
                               clio::run::PoolQuery::Federated(fed_id(i)),
                               "burst " + std::to_string(k)));
      }
    }
    for (auto &[i, f] : fs) {
      REQUIRE(f.Wait(60));
      REQUIRE(f->GetReturnCode() == 0);
      REQUIRE(host_of(f->reply_.str()) == hosts[i]);
    }
    HIPRINT("burst: {} tasks across {} federations OK", fs.size(),
            hosts.size());
  }
  for (size_t i = 0; i < hosts.size(); ++i) {
    REQUIRE(list_state(fed_id(i)) == "alive");
  }

  // --- Node failure: the last federation's node crashes while a task is
  // running on it. The task fails once the silence bound passes; the other
  // federations keep serving; new work to the dead one fails fast.
  const size_t victim = hosts.size() - 1;
  {
    auto f = echo.AsyncEcho(clio::run::PoolQuery::Federated(fed_id(victim)),
                            "slow", 120000);
    std::this_thread::sleep_for(std::chrono::seconds(1));
    auto t0 = Clock::now();
    REQUIRE(node("kill", hosts[victim]));
    if (victim > 0) {
      REQUIRE(ran_on(fed_id(0), hosts[0], 30));
    }
    REQUIRE(f.Wait(silence_s + 30));
    const double took = secs_since(t0);
    HIPRINT("crash of {}: in-flight task failed after {} s (silence {} s)",
            hosts[victim], took, silence_s);
    REQUIRE(static_cast<int>(f->GetReturnCode()) ==
            clio::run::kFederationDeadRc);
    REQUIRE(took >= silence_s * 0.5);

    auto t1 = Clock::now();
    auto g = echo.AsyncEcho(clio::run::PoolQuery::Federated(fed_id(victim)),
                            "dead?");
    REQUIRE(g.Wait(10));
    REQUIRE(static_cast<int>(g->GetReturnCode()) ==
            clio::run::kFederationDeadRc);
    REQUIRE(secs_since(t1) < 2.0);
    REQUIRE(list_state(fed_id(victim)) == "dead");
    for (size_t i = 0; i + 1 < hosts.size(); ++i) {
      REQUIRE(list_state(fed_id(i)) == "alive");
    }
  }

  // --- Recovery: the node comes back and serves again.
  REQUIRE(node("start", hosts[victim]));
  REQUIRE(wait_alive(victim, 60));
  REQUIRE(list_state(fed_id(victim)) == "alive");
  HIPRINT("{} recovered", hosts[victim]);

  // --- Restart: the first federation crashes and restarts while a task is
  // running on it. Its new incarnation fails the task as soon as it answers,
  // before the silence bound.
  {
    auto f = echo.AsyncEcho(clio::run::PoolQuery::Federated(fed_id(0)),
                            "slow", 120000);
    std::this_thread::sleep_for(std::chrono::seconds(1));
    auto t0 = Clock::now();
    REQUIRE(node("kill", hosts[0]));
    REQUIRE(node("start", hosts[0]));
    REQUIRE(f.Wait(silence_s + 30));
    const double took = secs_since(t0);
    HIPRINT("restart of {}: in-flight task failed after {} s (silence {} s)",
            hosts[0], took, silence_s);
    REQUIRE(static_cast<int>(f->GetReturnCode()) ==
            clio::run::kFederationDeadRc);
    REQUIRE(wait_alive(0, 60));
  }

  // Everyone serves at the end.
  for (size_t i = 0; i < hosts.size(); ++i) {
    REQUIRE(ran_on(fed_id(i), hosts[i], 30));
  }
}

SIMPLE_TEST_MAIN()
