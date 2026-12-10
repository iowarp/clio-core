#ifndef CLIO_ADMIN_AUTOGEN_METHODS_H_
#define CLIO_ADMIN_AUTOGEN_METHODS_H_

#include <clio_runtime/clio_runtime.h>
#include <string>
#include <vector>

/**
 * Auto-generated method definitions for admin
 */

namespace clio::run::admin {

namespace Method {
// Inherited methods
GLOBAL_CROSS_CONST clio::run::u32 kCreate = 0;
GLOBAL_CROSS_CONST clio::run::u32 kDestroy = 1;
GLOBAL_CROSS_CONST clio::run::u32 kMonitor = 9;

// admin-specific methods
GLOBAL_CROSS_CONST clio::run::u32 kGetOrCreatePool = 10;
GLOBAL_CROSS_CONST clio::run::u32 kDestroyPool = 11;
GLOBAL_CROSS_CONST clio::run::u32 kStopRuntime = 12;
GLOBAL_CROSS_CONST clio::run::u32 kFlush = 13;
GLOBAL_CROSS_CONST clio::run::u32 kSend = 14;
GLOBAL_CROSS_CONST clio::run::u32 kRecv = 15;
GLOBAL_CROSS_CONST clio::run::u32 kClientConnect = 16;
GLOBAL_CROSS_CONST clio::run::u32 kSubmitBatch = 18;
GLOBAL_CROSS_CONST clio::run::u32 kWreapDeadIpcs = 19;
GLOBAL_CROSS_CONST clio::run::u32 kClientRecv = 20;
GLOBAL_CROSS_CONST clio::run::u32 kClientSend = 21;
GLOBAL_CROSS_CONST clio::run::u32 kRegisterMemory = 22;
GLOBAL_CROSS_CONST clio::run::u32 kRestartContainers = 23;
GLOBAL_CROSS_CONST clio::run::u32 kAddNode = 24;
GLOBAL_CROSS_CONST clio::run::u32 kChangeAddressTable = 25;
GLOBAL_CROSS_CONST clio::run::u32 kMigrateContainers = 26;
GLOBAL_CROSS_CONST clio::run::u32 kHeartbeat = 27;
GLOBAL_CROSS_CONST clio::run::u32 kHeartbeatProbe = 28;
GLOBAL_CROSS_CONST clio::run::u32 kProbeRequest = 29;
GLOBAL_CROSS_CONST clio::run::u32 kRecoverContainers = 30;
GLOBAL_CROSS_CONST clio::run::u32 kSystemMonitor = 31;
GLOBAL_CROSS_CONST clio::run::u32 kAnnounceShutdown = 32;
GLOBAL_CROSS_CONST clio::run::u32 kRegisterGpuContainer = 33;
GLOBAL_CROSS_CONST clio::run::u32 kListContainers = 34;
GLOBAL_CROSS_CONST clio::run::u32 kQueryTaskProgress = 35;
GLOBAL_CROSS_CONST clio::run::u32 kRegisterFederation = 36;
GLOBAL_CROSS_CONST clio::run::u32 kEditFederation = 37;
GLOBAL_CROSS_CONST clio::run::u32 kListFederations = 38;
GLOBAL_CROSS_CONST clio::run::u32 kRemoveFederation = 39;

GLOBAL_CROSS_CONST clio::run::u32 kMaxMethodId = 40;

inline const std::vector<std::string>& GetMethodNames() {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> v(kMaxMethodId);
    v[0] = "Create";
    v[1] = "Destroy";
    v[9] = "Monitor";
    v[10] = "GetOrCreatePool";
    v[11] = "DestroyPool";
    v[12] = "StopRuntime";
    v[13] = "Flush";
    v[14] = "Send";
    v[15] = "Recv";
    v[16] = "ClientConnect";
    v[18] = "SubmitBatch";
    v[19] = "WreapDeadIpcs";
    v[20] = "ClientRecv";
    v[21] = "ClientSend";
    v[22] = "RegisterMemory";
    v[23] = "RestartContainers";
    v[24] = "AddNode";
    v[25] = "ChangeAddressTable";
    v[26] = "MigrateContainers";
    v[27] = "Heartbeat";
    v[28] = "HeartbeatProbe";
    v[29] = "ProbeRequest";
    v[30] = "RecoverContainers";
    v[31] = "SystemMonitor";
    v[32] = "AnnounceShutdown";
    v[33] = "RegisterGpuContainer";
    v[34] = "ListContainers";
    v[35] = "QueryTaskProgress";
    v[36] = "RegisterFederation";
    v[37] = "EditFederation";
    v[38] = "ListFederations";
    v[39] = "RemoveFederation";
    return v;
  }();
  return names;
}
}  // namespace Method

}  // namespace clio::run::admin

#endif  // ADMIN_AUTOGEN_METHODS_H_
