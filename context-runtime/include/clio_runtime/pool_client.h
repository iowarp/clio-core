/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */

/**
 * @file pool_client.h
 * Typed access to a pool's client, loaded through the pool's module
 * (#1509): PoolManager::MakePoolClient / GetPoolClient. The caller names a
 * pool and the interface it needs; which module implements the pool is the
 * runtime's to say.
 */

#ifndef CLIO_RUNTIME_POOL_CLIENT_H_
#define CLIO_RUNTIME_POOL_CLIENT_H_

#include <string>

#include "clio_runtime/container.h"
#include "clio_runtime/pool_manager.h"

namespace clio::run {

template <typename ClientT>
ClientT *PoolManager::MakePoolClient(const std::string &pool) {
  return dynamic_cast<ClientT *>(MakePoolClientBase(pool));
}

template <typename ClientT>
ClientT *PoolManager::GetPoolClient(const std::string &pool) {
  return dynamic_cast<ClientT *>(GetPoolClientBase(pool));
}

template <typename ClientT>
ClientT *PoolManager::GetPoolClient(PoolId pool_id) {
  return GetPoolClient<ClientT>(pool_id.ToString());
}

}  // namespace clio::run

#endif  // CLIO_RUNTIME_POOL_CLIENT_H_
