/*
 * Copyright (c) 2024, Gnosis Research Center, Illinois Institute of Technology
 * All rights reserved. BSD 3-Clause license.
 */
#ifndef CLIO_CTE_GENERIC_FS_API_H_
#define CLIO_CTE_GENERIC_FS_API_H_

#if defined(_WIN32)
#ifdef CLIO_CTE_GFS_BUILDING_DLL
#define CLIO_CTE_GFS_API __declspec(dllexport)
#else
#define CLIO_CTE_GFS_API __declspec(dllimport)
#endif
#else
#define CLIO_CTE_GFS_API __attribute__((visibility("default")))
#endif

#endif  // CLIO_CTE_GENERIC_FS_API_H_
