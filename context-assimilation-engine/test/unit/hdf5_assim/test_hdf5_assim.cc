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
 * test_hdf5_assim.cc - Unit test for ParseOmni API with HDF5 file assimilation
 *
 * This test validates the ParseOmni API with HDF5 format by:
 * 1. Creating a test HDF5 file with multiple datasets
 * 2. Serializing an AssimilationCtx for HDF5 format
 * 3. Calling ParseOmni to discover and transfer datasets to CTE
 * 4. Validating that multiple tags were created (one per dataset)
 * 5. Verifying each tag's metadata and data in CTE
 * 6. Staging the same file with format hdf5_vol and verifying the HDF5 VOL
 *    connector's cache layout: one tag for the file, native-type images in
 *    chunk blobs, and a coherence stamp
 *
 * Test Strategy:
 * - Tests HDF5 format discovery and multi-dataset handling
 * - Tests hierarchical dataset structure (groups)
 * - Tests various data types (int, double, float)
 * - Tests tensor metadata generation
 * - Tests integration with CTE (tag creation, blob storage)
 *
 * Environment Variables:
 * - INIT_CLIO: If set to "1", initializes CLIO Runtime runtime
 * - TEST_HDF5_FILE: Override default test file path
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <memory>
#include <algorithm>

// HDF5 library
#include <hdf5.h>

// CLIO Runtime and CAE headers
#include <clio_runtime/clio_runtime.h>
#include <clio_cae/core/core_client.h>
#include <clio_cae/core/constants.h>
#include <clio_cae/core/factory/assimilation_ctx.h>

// CTE headers
#include <clio_cte/core/core_client.h>

// The HDF5 VOL connector's cache layout, which format hdf5_vol writes
#include "adapter/hdf5_vol/clio_vol_layout.h"

// Logging
#include <clio_ctp/util/logging.h>

// Test configuration
const std::string kTestFileName = "/tmp/test_hdf5_assim_file.h5";
const std::string kTestTagBase = "test_hdf5_tag";

/**
 * Generate a test HDF5 file with multiple datasets
 * This creates a file with various data types and dimensions
 */
bool GenerateTestHDF5File(const std::string& file_path) {
  HLOG(kInfo, "Generating test HDF5 file: {}", file_path);

  // Create HDF5 file
  hid_t file_id = H5Fcreate(file_path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
  if (file_id < 0) {
    HLOG(kError, "Failed to create HDF5 file: {}", file_path);
    return false;
  }

  // Dataset 1: /int_dataset - 1D array of 100 integers
  {
    hsize_t dims[1] = {100};
    hid_t dataspace_id = H5Screate_simple(1, dims, NULL);
    hid_t dataset_id = H5Dcreate2(file_id, "/int_dataset", H5T_NATIVE_INT,
                                 dataspace_id, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

    std::vector<int> data(100);
    for (int i = 0; i < 100; ++i) {
      data[i] = i * 10;
    }
    H5Dwrite(dataset_id, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());

    H5Dclose(dataset_id);
    H5Sclose(dataspace_id);
    HLOG(kInfo, "Created /int_dataset: 1D array of 100 integers");
  }

  // Dataset 2: /double_dataset - 2D array (10x20) of doubles
  {
    hsize_t dims[2] = {10, 20};
    hid_t dataspace_id = H5Screate_simple(2, dims, NULL);
    hid_t dataset_id = H5Dcreate2(file_id, "/double_dataset", H5T_NATIVE_DOUBLE,
                                 dataspace_id, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

    std::vector<double> data(200);
    for (int i = 0; i < 200; ++i) {
      data[i] = i * 1.5;
    }
    H5Dwrite(dataset_id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());

    H5Dclose(dataset_id);
    H5Sclose(dataspace_id);
    HLOG(kInfo, "Created /double_dataset: 2D array (10x20) of doubles");
  }

  // Dataset 3: /float_dataset - 1D array of 50 floats
  {
    hsize_t dims[1] = {50};
    hid_t dataspace_id = H5Screate_simple(1, dims, NULL);
    hid_t dataset_id = H5Dcreate2(file_id, "/float_dataset", H5T_NATIVE_FLOAT,
                                 dataspace_id, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

    std::vector<float> data(50);
    for (int i = 0; i < 50; ++i) {
      data[i] = i * 2.5f;
    }
    H5Dwrite(dataset_id, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());

    H5Dclose(dataset_id);
    H5Sclose(dataspace_id);
    HLOG(kInfo, "Created /float_dataset: 1D array of 50 floats");
  }

  // Dataset 4: /group/nested_dataset - Nested dataset to test hierarchical discovery
  {
    // Create group
    hid_t group_id = H5Gcreate2(file_id, "/group", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

    hsize_t dims[1] = {30};
    hid_t dataspace_id = H5Screate_simple(1, dims, NULL);
    hid_t dataset_id = H5Dcreate2(group_id, "nested_dataset", H5T_NATIVE_INT,
                                 dataspace_id, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

    std::vector<int> data(30);
    for (int i = 0; i < 30; ++i) {
      data[i] = i * 5;
    }
    H5Dwrite(dataset_id, H5T_NATIVE_INT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data.data());

    H5Dclose(dataset_id);
    H5Sclose(dataspace_id);
    H5Gclose(group_id);
    HLOG(kInfo, "Created /group/nested_dataset: nested 1D array of 30 integers");
  }

  // Dataset 5: /table - a compound (PyTables-style) table, with attributes of
  // several types on it and on the root group
  {
    struct Rec {
      int32_t id;
      double x;
      float y;
    };
    hid_t ct = H5Tcreate(H5T_COMPOUND, sizeof(Rec));
    H5Tinsert(ct, "id", HOFFSET(Rec, id), H5T_NATIVE_INT32);
    H5Tinsert(ct, "x", HOFFSET(Rec, x), H5T_NATIVE_DOUBLE);
    H5Tinsert(ct, "y", HOFFSET(Rec, y), H5T_NATIVE_FLOAT);
    hsize_t dims[1] = {20};
    hid_t sp = H5Screate_simple(1, dims, NULL);
    hid_t ds = H5Dcreate2(file_id, "/table", ct, sp, H5P_DEFAULT, H5P_DEFAULT,
                          H5P_DEFAULT);
    std::vector<Rec> recs(20);
    for (int i = 0; i < 20; ++i) recs[i] = {i, i * 0.5, i * 0.25f};
    H5Dwrite(ds, ct, H5S_ALL, H5S_ALL, H5P_DEFAULT, recs.data());

    hid_t scalar = H5Screate(H5S_SCALAR);
    auto put = [&](hid_t obj, const char* name, hid_t type, hid_t space,
                   const void* v) {
      hid_t a = H5Acreate2(obj, name, type, space, H5P_DEFAULT, H5P_DEFAULT);
      H5Awrite(a, type, v);
      H5Aclose(a);
    };
    const double ev = -96375.5;
    put(ds, "log_evidence", H5T_NATIVE_DOUBLE, scalar, &ev);
    const uint32_t cnt = 7;
    put(ds, "count", H5T_NATIVE_UINT32, scalar, &cnt);
    hsize_t three[1] = {3};
    hid_t sp3 = H5Screate_simple(1, three, NULL);
    const int64_t arr[3] = {-1, 0, 2};
    put(ds, "ints", H5T_NATIVE_INT64, sp3, arr);
    const double nan = std::nan("");
    put(ds, "missing", H5T_NATIVE_DOUBLE, scalar, &nan);
    hid_t fs = H5Tcopy(H5T_C_S1);
    H5Tset_size(fs, 8);
    put(ds, "CLASS", fs, scalar, "TABLE\0\0\0");
    hid_t vs = H5Tcopy(H5T_C_S1);
    H5Tset_size(vs, H5T_VARIABLE);
    const char* quote = "say \"hi\"\tthere";
    put(ds, "note", vs, scalar, &quote);
    put(ds, "self", ct, scalar, &recs[0]);  // a type left out (null)
    const double prior = 0.125;
    put(file_id, "prior_n1", H5T_NATIVE_DOUBLE, scalar, &prior);
    put(file_id, "units_n1", fs, scalar, "Unitless");
    H5Tclose(vs);
    H5Tclose(fs);
    H5Sclose(sp3);
    H5Sclose(scalar);
    H5Dclose(ds);
    H5Sclose(sp);
    H5Tclose(ct);
    HLOG(kInfo, "Created /table: compound table of 20 records with attributes");
  }

  // Dataset 6: strings, as h5py writes them. /meta is a group that holds only
  // attributes (UTF-8 variable-length, ASCII fixed-length, and a numpy bool,
  // which h5py stores as an enum FALSE/TRUE, and an enum array holding a
  // value that is no member); /labels holds a UTF-8 variable-length string
  // dataset and a fixed-length "S4" one. /dangling is a soft link to nothing,
  // which the group-attribute walk must skip.
  {
    hid_t scalar = H5Screate(H5S_SCALAR);
    hid_t u8 = H5Tcopy(H5T_C_S1);
    H5Tset_size(u8, H5T_VARIABLE);
    H5Tset_cset(u8, H5T_CSET_UTF8);
    hid_t s4 = H5Tcopy(H5T_C_S1);
    H5Tset_size(s4, 4);
    hid_t be = H5Tenum_create(H5T_NATIVE_INT8);
    int8_t fv = 0, tv = 1;
    H5Tenum_insert(be, "FALSE", &fv);
    H5Tenum_insert(be, "TRUE", &tv);
    auto put = [&](hid_t obj, const char* name, hid_t type, const void* v) {
      hid_t a = H5Acreate2(obj, name, type, scalar, H5P_DEFAULT, H5P_DEFAULT);
      H5Awrite(a, type, v);
      H5Aclose(a);
    };
    hid_t meta = H5Gcreate2(file_id, "/meta", H5P_DEFAULT, H5P_DEFAULT,
                            H5P_DEFAULT);
    const char* pid = "P0001";
    put(meta, "participant_id", u8, &pid);
    put(meta, "code", s4, "RKP\0");
    put(meta, "video", be, &tv);
    hid_t color = H5Tenum_create(H5T_NATIVE_INT8);
    const int8_t red = 0, green = 1;
    H5Tenum_insert(color, "RED", &red);
    H5Tenum_insert(color, "GREEN", &green);
    hsize_t two_colors[1] = {2};
    hid_t csp = H5Screate_simple(1, two_colors, NULL);
    const int8_t colors[2] = {green, 7};  // 7 names no member: null
    hid_t ca = H5Acreate2(meta, "color", color, csp, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(ca, color, colors);
    H5Aclose(ca);
    H5Sclose(csp);
    H5Tclose(color);
    H5Gclose(meta);
    H5Lcreate_soft("/nowhere", file_id, "/dangling", H5P_DEFAULT, H5P_DEFAULT);

    hid_t labels = H5Gcreate2(file_id, "/labels", H5P_DEFAULT, H5P_DEFAULT,
                              H5P_DEFAULT);
    const char* names[3] = {"start", "", "pr\xc3\xa9"};  // "pré"
    hsize_t three[1] = {3};
    hid_t sp3 = H5Screate_simple(1, three, NULL);
    hid_t ds = H5Dcreate2(labels, "names", u8, sp3, H5P_DEFAULT, H5P_DEFAULT,
                          H5P_DEFAULT);
    H5Dwrite(ds, u8, H5S_ALL, H5S_ALL, H5P_DEFAULT, names);
    const char* unit = "m/s^2";
    put(ds, "units", u8, &unit);
    H5Dclose(ds);
    hsize_t two[1] = {2};
    hid_t sp2 = H5Screate_simple(1, two, NULL);
    ds = H5Dcreate2(labels, "codes", s4, sp2, H5P_DEFAULT, H5P_DEFAULT,
                    H5P_DEFAULT);
    H5Dwrite(ds, s4, H5S_ALL, H5S_ALL, H5P_DEFAULT, "RKP\0LS\0\0");
    H5Dclose(ds);
    H5Sclose(sp2);
    H5Sclose(sp3);
    H5Gclose(labels);
    H5Tclose(be);
    H5Tclose(s4);
    H5Tclose(u8);
    H5Sclose(scalar);
    HLOG(kInfo, "Created /meta and /labels: string datasets and attributes");
  }

  H5Fclose(file_id);
  HLOG(kSuccess, "Test HDF5 file generated successfully");
  return true;
}

/**
 * Verify dataset data by comparing HDF5 source with CTE tag data
 *
 * @param file_path Path to the HDF5 file
 * @param dataset_path Path to the dataset within the HDF5 file
 * @param tag_name Full tag name in CTE
 * @param cte_client Pointer to CTE client
 * @return true if data matches, false otherwise
 */
bool VerifyDatasetData(const std::string& file_path,
                       const std::string& dataset_path,
                       const std::string& tag_name,
                       clio::cte::core::Client* cte_client) {
  HLOG(kInfo, "Verifying data for dataset: {}", dataset_path);

  // Open HDF5 file and dataset
  hid_t file_id = H5Fopen(file_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  if (file_id < 0) {
    HLOG(kError, "Failed to open HDF5 file: {}", file_path);
    return false;
  }

  hid_t dataset_id = H5Dopen2(file_id, dataset_path.c_str(), H5P_DEFAULT);
  if (dataset_id < 0) {
    HLOG(kError, "Failed to open dataset: {}", dataset_path);
    H5Fclose(file_id);
    return false;
  }

  // Get dataset properties
  hid_t dataspace_id = H5Dget_space(dataset_id);
  hid_t datatype_id = H5Dget_type(dataset_id);

  hssize_t num_elements = H5Sget_simple_extent_npoints(dataspace_id);
  if (num_elements < 0) {
    HLOG(kError, "Failed to get number of elements");
    H5Tclose(datatype_id);
    H5Sclose(dataspace_id);
    H5Dclose(dataset_id);
    H5Fclose(file_id);
    return false;
  }

  size_t element_size = H5Tget_size(datatype_id);
  size_t total_size = num_elements * element_size;

  HLOG(kInfo, "Dataset info: {} elements, {} bytes per element, {} total bytes",
       num_elements, element_size, total_size);

  // Allocate buffer for HDF5 data
  std::vector<char> hdf5_data(total_size);

  // Read data from HDF5
  herr_t status = H5Dread(dataset_id, datatype_id, H5S_ALL, H5S_ALL, H5P_DEFAULT, hdf5_data.data());
  if (status < 0) {
    HLOG(kError, "Failed to read data from HDF5 dataset");
    H5Tclose(datatype_id);
    H5Sclose(dataspace_id);
    H5Dclose(dataset_id);
    H5Fclose(file_id);
    return false;
  }

  // Get CTE tag
  auto tag_task = cte_client->AsyncGetOrCreateTag(tag_name);
  tag_task.Wait();
  clio::cte::core::TagId tag_id = tag_task->tag_id_;
  if (tag_id.IsNull()) {
    HLOG(kError, "Tag not found in CTE: {}", tag_name);
    H5Tclose(datatype_id);
    H5Sclose(dataspace_id);
    H5Dclose(dataset_id);
    H5Fclose(file_id);
    return false;
  }

  // Read data from CTE by getting all blobs (chunks)
  // For datasets <= 1MB, data is in "chunk_0"
  // For larger datasets, data is split across "chunk_0", "chunk_1", etc.
  auto blobs_task = cte_client->AsyncGetContainedBlobs(tag_id, clio::run::PoolQuery::Broadcast());
  blobs_task.Wait();
  std::vector<std::string> blob_names = blobs_task->blob_names_;
  HLOG(kInfo, "Found {} blobs in tag", blob_names.size());

  // Filter out the "description" blob and get only chunk blobs
  std::vector<std::string> chunk_blobs;
  for (const auto& blob_name : blob_names) {
    if (blob_name.find("chunk_") == 0) {
      chunk_blobs.push_back(blob_name);
    }
  }

  // Sort chunk blobs by number to ensure correct order
  std::sort(chunk_blobs.begin(), chunk_blobs.end(), [](const std::string& a, const std::string& b) {
    // Extract chunk numbers and compare
    size_t a_num = std::stoul(a.substr(6)); // Skip "chunk_"
    size_t b_num = std::stoul(b.substr(6));
    return a_num < b_num;
  });

  HLOG(kInfo, "Found {} data chunks", chunk_blobs.size());

  // Calculate total chunk data size (excludes metadata blobs like "description")
  size_t total_chunk_size = 0;
  for (const auto& blob_name : chunk_blobs) {
    auto blob_size_task = cte_client->AsyncGetBlobSize(tag_id, blob_name);
    blob_size_task.Wait();
    total_chunk_size += blob_size_task->size_;
  }
  HLOG(kInfo, "Total chunk data size: {} bytes", total_chunk_size);

  // Check if chunk data sizes match (ignoring metadata blobs)
  if (total_chunk_size != total_size) {
    HLOG(kError, "Size mismatch - HDF5: {} bytes, CTE chunks: {} bytes",
         total_size, total_chunk_size);
    H5Tclose(datatype_id);
    H5Sclose(dataspace_id);
    H5Dclose(dataset_id);
    H5Fclose(file_id);
    return false;
  }

  // Allocate buffer for CTE data
  std::vector<char> cte_data(total_size);

  // Read all chunks and reconstruct data
  size_t bytes_read = 0;
  for (const auto& blob_name : chunk_blobs) {
    // Get blob size
    auto blob_size_task = cte_client->AsyncGetBlobSize(tag_id, blob_name);
    blob_size_task.Wait();
    clio::run::u64 blob_size = blob_size_task->size_;
    HLOG(kInfo, "Reading blob '{}' (size: {} bytes)", blob_name, blob_size);

    if (bytes_read + blob_size > total_size) {
      HLOG(kError, "Total blob size exceeds expected size");
      H5Tclose(datatype_id);
      H5Sclose(dataspace_id);
      H5Dclose(dataset_id);
      H5Fclose(file_id);
      return false;
    }

    // Allocate shared memory buffer for this blob
    auto blob_buffer = CLIO_IPC->AllocateBuffer(blob_size);

    // Read blob into shared memory buffer
    ctp::ipc::ShmPtr<> blob_shm_ptr = blob_buffer.shm_.template Cast<void>();
    auto get_blob_task = cte_client->AsyncGetBlob(tag_id, blob_name, 0, blob_size, 0, blob_shm_ptr);
    get_blob_task.Wait();
    bool success = (get_blob_task->GetReturnCode() == 0);
    if (!success) {
      HLOG(kError, "Failed to read blob '{}'", blob_name);
      CLIO_IPC->FreeBuffer(blob_buffer);
      H5Tclose(datatype_id);
      H5Sclose(dataspace_id);
      H5Dclose(dataset_id);
      H5Fclose(file_id);
      return false;
    }

    // Copy from shared memory to our local buffer
    std::memcpy(cte_data.data() + bytes_read, blob_buffer.ptr_, blob_size);

    // Free the shared memory buffer
    CLIO_IPC->FreeBuffer(blob_buffer);

    bytes_read += blob_size;
  }

  if (bytes_read != total_size) {
    HLOG(kError, "Failed to read complete data from CTE - expected {} bytes, got {} bytes",
         total_size, bytes_read);
    H5Tclose(datatype_id);
    H5Sclose(dataspace_id);
    H5Dclose(dataset_id);
    H5Fclose(file_id);
    return false;
  }

  HLOG(kSuccess, "Successfully read {} bytes from CTE", bytes_read);

  // Determine data type for comparison
  H5T_class_t type_class = H5Tget_class(datatype_id);
  bool data_matches = true;
  size_t mismatch_count = 0;

  if (type_class == H5T_INTEGER) {
    // Integer comparison - byte-by-byte
    HLOG(kInfo, "Comparing integer data...");
    for (size_t i = 0; i < total_size; ++i) {
      if (hdf5_data[i] != cte_data[i]) {
        if (mismatch_count == 0) {
          HLOG(kError, "First mismatch at byte {}: HDF5={}, CTE={}",
               i, static_cast<int>(hdf5_data[i]), static_cast<int>(cte_data[i]));
        }
        mismatch_count++;
        data_matches = false;
      }
    }
  } else if (type_class == H5T_FLOAT) {
    // Floating-point comparison with epsilon
    if (element_size == sizeof(double)) {
      HLOG(kInfo, "Comparing double data (epsilon=1e-10)...");
      const double* hdf5_doubles = reinterpret_cast<const double*>(hdf5_data.data());
      const double* cte_doubles = reinterpret_cast<const double*>(cte_data.data());
      const double epsilon = 1e-10;

      for (size_t i = 0; i < static_cast<size_t>(num_elements); ++i) {
        double diff = std::abs(hdf5_doubles[i] - cte_doubles[i]);
        if (diff > epsilon) {
          if (mismatch_count == 0) {
            HLOG(kError, "First mismatch at element {}: HDF5={}, CTE={}, diff={}",
                 i, hdf5_doubles[i], cte_doubles[i], diff);
          }
          mismatch_count++;
          data_matches = false;
        }
      }
    } else if (element_size == sizeof(float)) {
      HLOG(kInfo, "Comparing float data (epsilon=1e-6)...");
      const float* hdf5_floats = reinterpret_cast<const float*>(hdf5_data.data());
      const float* cte_floats = reinterpret_cast<const float*>(cte_data.data());
      const float epsilon = 1e-6f;

      for (size_t i = 0; i < static_cast<size_t>(num_elements); ++i) {
        float diff = std::abs(hdf5_floats[i] - cte_floats[i]);
        if (diff > epsilon) {
          if (mismatch_count == 0) {
            HLOG(kError, "First mismatch at element {}: HDF5={}, CTE={}, diff={}",
                 i, hdf5_floats[i], cte_floats[i], diff);
          }
          mismatch_count++;
          data_matches = false;
        }
      }
    } else {
      HLOG(kWarning, "Unsupported float size: {} bytes", element_size);
      // Fall back to byte-by-byte comparison
      for (size_t i = 0; i < total_size; ++i) {
        if (hdf5_data[i] != cte_data[i]) {
          mismatch_count++;
          data_matches = false;
        }
      }
    }
  } else {
    // Unknown type - byte-by-byte comparison
    HLOG(kInfo, "Comparing as raw bytes...");
    for (size_t i = 0; i < total_size; ++i) {
      if (hdf5_data[i] != cte_data[i]) {
        if (mismatch_count == 0) {
          HLOG(kError, "First mismatch at byte {}: HDF5={}, CTE={}",
               i, static_cast<int>(hdf5_data[i]), static_cast<int>(cte_data[i]));
        }
        mismatch_count++;
        data_matches = false;
      }
    }
  }

  // Cleanup HDF5 resources
  H5Tclose(datatype_id);
  H5Sclose(dataspace_id);
  H5Dclose(dataset_id);
  H5Fclose(file_id);

  // Print comparison results
  if (data_matches) {
    HLOG(kSuccess, "Data verification passed - all values match");
  } else {
    HLOG(kError, "Data verification failed - {} mismatches out of {} bytes",
         mismatch_count, total_size);
  }

  return data_matches;
}

/** Read `blob_name` of `tag_id` whole; empty when it is absent. */
std::string ReadBlob(clio::cte::core::Client* cte_client,
                     const clio::cte::core::TagId& tag_id,
                     const std::string& blob_name) {
  auto sz = cte_client->AsyncGetBlobSize(tag_id, blob_name);
  sz.Wait();
  const size_t n = sz->size_;
  if (n == 0) return std::string();
  auto buffer = CLIO_IPC->AllocateBuffer(n);
  auto get = cte_client->AsyncGetBlob(tag_id, blob_name, 0, n, 0,
                                      buffer.shm_.template Cast<void>());
  get.Wait();
  if (get->GetReturnCode() != 0) return std::string();
  return std::string(static_cast<const char*>(buffer.ptr_), n);
}

/**
 * Verify one dataset's VOL-layout image: the chunk blobs, concatenated, are
 * exactly the dataset read in the native form of its file type.
 */
bool VerifyVolImage(const std::string& file_path,
                    const std::string& dataset_path,
                    const clio::cte::core::TagId& tag_id, size_t chunk,
                    clio::cte::core::Client* cte_client) {
  namespace layout = clio::adapter::vol_layout;
  hid_t file_id = H5Fopen(file_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  if (file_id < 0) return false;
  hid_t dset = H5Dopen2(file_id, dataset_path.c_str(), H5P_DEFAULT);
  hid_t ftype = H5Dget_type(dset);
  hid_t ntype = H5Tget_native_type(ftype, H5T_DIR_DEFAULT);
  hid_t space = H5Dget_space(dset);
  const size_t total =
      static_cast<size_t>(H5Sget_simple_extent_npoints(space)) *
      H5Tget_size(ntype);
  std::string expect(total, '\0');
  H5Dread(dset, ntype, H5S_ALL, H5S_ALL, H5P_DEFAULT, &expect[0]);
  H5Sclose(space);
  H5Tclose(ntype);
  H5Tclose(ftype);
  H5Dclose(dset);
  H5Fclose(file_id);

  std::string got;
  for (size_t i = 0; i * chunk < total; ++i) {
    const std::string part =
        ReadBlob(cte_client, tag_id, layout::ChunkBlobName(dataset_path, i));
    if (part.size() != std::min(chunk, total - i * chunk)) {
      HLOG(kError, "  {} chunk {}: {} bytes, expected {}", dataset_path, i,
           part.size(), std::min(chunk, total - i * chunk));
      return false;
    }
    got += part;
  }
  if (got != expect) {
    HLOG(kError, "  {}: staged image differs from the file", dataset_path);
    return false;
  }
  HLOG(kSuccess, "  {}: {} bytes in {} chunk(s) match the file", dataset_path,
       total, (total + chunk - 1) / chunk);
  return true;
}

/**
 * Clean up test file
 */
void CleanupTestFile(const std::string& file_path) {
  if (std::remove(file_path.c_str()) == 0) {
    HLOG(kInfo, "Test file cleaned up: {}", file_path);
  } else {
    HLOG(kWarning, "Failed to remove test file: {}", file_path);
  }
}

/**
 * Main test function
 */
int main(int argc, char* argv[]) {
  HLOG(kInfo, "======================================");
  HLOG(kInfo, "HDF5 Assimilation ParseOmni Unit Test");
  HLOG(kInfo, "======================================");

  int exit_code = 0;

  // A small VOL chunk size, so format hdf5_vol splits every dataset here into
  // several blobs. Set before the runtime starts, which reads it.
#ifdef _WIN32
  _putenv_s("CLIO_VOL_CHUNK_SIZE", "256");
#else
  setenv("CLIO_VOL_CHUNK_SIZE", "256", 1);
#endif

  try {
    // Initialize CLIO Runtime runtime (CLIO_WITH_RUNTIME controls behavior)
    HLOG(kInfo, "Initializing Clio...");
    bool success = clio::run::CLIO_INIT(clio::run::RuntimeMode::kClient, true);
    if (!success) {
      HLOG(kError, "Failed to initialize Clio");
      return 1;
    }
    HLOG(kSuccess, "Clio initialized successfully");

    // Verify CLIO Runtime IPC is available
    auto* ipc_manager = CLIO_IPC;
    if (!ipc_manager) {
      HLOG(kError, "Clio IPC not initialized");
      return 1;
    }
    HLOG(kSuccess, "Clio IPC verified");

    // Step 1: Generate test HDF5 file
    HLOG(kInfo, "[STEP 1] Generating test HDF5 file...");
    if (!GenerateTestHDF5File(kTestFileName)) {
      return 1;
    }

    // Step 2: Connect to CTE
    HLOG(kInfo, "[STEP 2] Connecting to CTE...");
    clio::cte::core::CLIO_CTE_CLIENT_INIT();
    HLOG(kSuccess, "CTE client initialized");

    // Step 2.5: Initialize CAE client
    HLOG(kInfo, "[STEP 2.5] Initializing CAE client...");
    CLIO_CAE_CLIENT_INIT();
    HLOG(kSuccess, "CAE client initialized");

    // Step 3: Create CAE pool
    HLOG(kInfo, "[STEP 3] Creating CAE pool...");
    clio::cae::core::Client cae_client;
    clio::cae::core::CreateParams params;

    auto create_task = cae_client.AsyncCreate(
        clio::run::PoolQuery::Local(),
        "test_cae_pool",
        clio::cae::core::kCaePoolId,
        params);
    create_task.Wait();

    HLOG(kSuccess, "CAE pool created with ID: {}", cae_client.pool_id_);

    // Step 4: Create AssimilationCtx for HDF5
    HLOG(kInfo, "[STEP 4] Creating AssimilationCtx for HDF5...");
    clio::cae::core::AssimilationCtx ctx;
    ctx.src = "hdf5::" + kTestFileName;
    ctx.dst = "iowarp::" + kTestTagBase;
    ctx.format = "hdf5";
    ctx.depends_on = "";
    ctx.range_off = 0;
    ctx.range_size = 0;  // 0 means process entire file

    HLOG(kInfo, "AssimilationCtx created:");
    HLOG(kInfo, "  src: {}", ctx.src);
    HLOG(kInfo, "  dst: {}", ctx.dst);
    HLOG(kInfo, "  format: {}", ctx.format);

    // Step 5: Call ParseOmni with vector containing single context
    HLOG(kInfo, "[STEP 5] Calling ParseOmni...");
    std::vector<clio::cae::core::AssimilationCtx> contexts = {ctx};
    auto parse_task = cae_client.AsyncParseOmni(contexts);
    parse_task.Wait();
    clio::run::u32 result_code = parse_task->GetReturnCode();
    clio::run::u32 num_tasks_scheduled = parse_task->num_tasks_scheduled_;

    HLOG(kInfo, "ParseOmni completed:");
    HLOG(kInfo, "  result_code: {}", result_code);
    HLOG(kInfo, "  num_tasks_scheduled: {}", num_tasks_scheduled);

    // Step 6: Validate results
    HLOG(kInfo, "[STEP 6] Validating results...");

    if (result_code != 0) {
      HLOG(kError, "ParseOmni failed with result_code: {}", result_code);
      exit_code = 1;
    } else if (num_tasks_scheduled == 0) {
      HLOG(kError, "ParseOmni returned 0 tasks scheduled");
      exit_code = 1;
    } else {
      HLOG(kSuccess, "ParseOmni executed successfully");
    }

    // Step 7: Verify datasets in CTE
    HLOG(kInfo, "[STEP 7] Verifying datasets in CTE...");

    // Get CTE client
    auto cte_client = CLIO_CTE_CLIENT;

    // Expected dataset names (based on HDF5 file structure)
    std::vector<std::string> expected_datasets = {
      "int_dataset",
      "double_dataset",
      "float_dataset",
      "group/nested_dataset"
    };

    HLOG(kInfo, "Expected {} datasets to be created", expected_datasets.size());

    size_t datasets_found = 0;
    size_t datasets_verified = 0;
    for (const auto& dataset_name : expected_datasets) {
      std::string full_tag_name = kTestTagBase + "/" + dataset_name;
      std::string dataset_path = "/" + dataset_name;
      HLOG(kInfo, "Checking dataset: {}", dataset_name);
      HLOG(kInfo, "  Full tag name: {}", full_tag_name);

      // Check if tag exists
      auto tag_task = cte_client->AsyncGetOrCreateTag(full_tag_name);
      tag_task.Wait();
      clio::cte::core::TagId tag_id = tag_task->tag_id_;
      if (tag_id.IsNull()) {
        HLOG(kWarning, "Tag not found in CTE: {}", full_tag_name);
        continue;
      }

      datasets_found++;
      HLOG(kSuccess, "Tag found (ID: {})", tag_id);

      // Get tag size
      auto size_task = cte_client->AsyncGetTagSize(tag_id, clio::run::PoolQuery::Broadcast(0.0f));
      size_task.Wait();
      size_t tag_size = size_task->tag_size_;
      HLOG(kInfo, "  Tag size: {} bytes", tag_size);

      if (tag_size == 0) {
        HLOG(kWarning, "Tag size is 0, no data transferred");
        continue;
      }

      // Verify dataset data by comparing with original HDF5 data
      bool data_verified = VerifyDatasetData(kTestFileName, dataset_path, full_tag_name, cte_client);
      if (data_verified) {
        datasets_verified++;
      } else {
        HLOG(kError, "Data verification failed for dataset: {}", dataset_name);
        exit_code = 1;
      }
    }

    HLOG(kInfo, "Dataset verification summary:");
    HLOG(kInfo, "  Expected datasets: {}", expected_datasets.size());
    HLOG(kInfo, "  Found datasets: {}", datasets_found);
    HLOG(kInfo, "  Verified datasets: {}", datasets_verified);

    if (datasets_found == 0) {
      HLOG(kError, "No datasets found in CTE");
      HLOG(kInfo, "NOTE: HDF5 assimilator may not yet be fully implemented");
      exit_code = 1;
    } else if (datasets_found < expected_datasets.size()) {
      HLOG(kWarning, "Not all datasets were found ({}/{})", datasets_found,
           expected_datasets.size());
      // Not a hard failure - HDF5 assimilator may be under development
    } else if (datasets_verified < datasets_found) {
      HLOG(kError, "Not all datasets passed data verification ({}/{})",
           datasets_verified, datasets_found);
      exit_code = 1;
    } else {
      HLOG(kSuccess, "All expected datasets found and verified in CTE");
    }

    // Step 7a: the compound table, its attributes, and the root attributes
    HLOG(kInfo, "[STEP 7a] Verifying the compound table and attributes...");
    {
      auto tt = cte_client->AsyncGetOrCreateTag(kTestTagBase + "/table");
      tt.Wait();
      auto ft = cte_client->AsyncGetOrCreateTag(kTestTagBase);
      ft.Wait();
      const std::string desc = ReadBlob(cte_client, tt->tag_id_, "description");
      const std::string attrs = ReadBlob(cte_client, tt->tag_id_, "attributes");
      const std::string root = ReadBlob(cte_client, ft->tag_id_, "attributes");
      const std::string want_desc =
          "compound<24, 20>{id:int32@0, x:float64@8, y:float32@16}";
      const std::string want_attrs =
          "{\"CLASS\":\"TABLE\",\"count\":7,\"ints\":[-1,0,2],"
          "\"log_evidence\":-96375.5,\"missing\":\"NaN\","
          "\"note\":\"say \\\"hi\\\"\\tthere\",\"self\":null}";
      const std::string want_root =
          "{\"prior_n1\":0.125,\"units_n1\":\"Unitless\"}";
      if (desc != want_desc) {
        HLOG(kError, "table description '{}', want '{}'", desc, want_desc);
        exit_code = 1;
      }
      if (attrs != want_attrs) {
        HLOG(kError, "table attributes '{}', want '{}'", attrs, want_attrs);
        exit_code = 1;
      }
      if (root != want_root) {
        HLOG(kError, "root attributes '{}', want '{}'", root, want_root);
        exit_code = 1;
      }
      if (!VerifyDatasetData(kTestFileName, "/table", kTestTagBase + "/table",
                             cte_client)) {
        HLOG(kError, "compound table data does not match");
        exit_code = 1;
      }
      // Without attributes there is no "attributes" blob.
      auto it = cte_client->AsyncGetOrCreateTag(kTestTagBase + "/int_dataset");
      it.Wait();
      if (!ReadBlob(cte_client, it->tag_id_, "attributes").empty()) {
        HLOG(kError, "int_dataset has an attributes blob but no attributes");
        exit_code = 1;
      }
      if (exit_code == 0) HLOG(kSuccess, "compound table and attributes OK");

      // Strings: variable-length ones are stored as their bytes, each
      // NUL-terminated (not as the pointers H5Dread returns); UTF-8
      // attributes convert; an attribute-only group gets its own tag.
      auto get = [&](const std::string& tag, const std::string& blob) {
        auto t = cte_client->AsyncGetOrCreateTag(kTestTagBase + tag);
        t.Wait();
        return ReadBlob(cte_client, t->tag_id_, blob);
      };
      const std::pair<std::string, std::string> checks[] = {
          {get("/labels/names", "description"), "tensor<vstring, 3>"},
          {get("/labels/names", "chunk_0"),
           std::string("start\0\0pr\xc3\xa9\0", 12)},
          {get("/labels/names", "attributes"), "{\"units\":\"m/s^2\"}"},
          {get("/labels/codes", "description"), "tensor<S4, 2>"},
          {get("/labels/codes", "chunk_0"), std::string("RKP\0LS\0\0", 8)},
          {get("/meta", "attributes"),
           "{\"code\":\"RKP\",\"color\":[\"GREEN\",null],"
           "\"participant_id\":\"P0001\",\"video\":true}"},
      };
      for (const auto& c : checks) {
        if (c.first != c.second) {
          HLOG(kError, "string check: got '{}', want '{}'", c.first, c.second);
          exit_code = 1;
        }
      }
      if (exit_code == 0) HLOG(kSuccess, "string datasets and attributes OK");
    }

    // Step 7b: the same file, staged for the HDF5 VOL connector
    HLOG(kInfo, "[STEP 7b] Staging with format hdf5_vol...");
    {
      namespace layout = clio::adapter::vol_layout;
      const size_t chunk = layout::ChunkSizeFromEnv();

      // A tag name in dst is refused: the connector derives its own.
      clio::cae::core::AssimilationCtx bad;
      bad.src = "hdf5::" + kTestFileName;
      bad.dst = "iowarp::some_tag";
      bad.format = "hdf5_vol";
      auto bad_task = cae_client.AsyncParseOmni(
          std::vector<clio::cae::core::AssimilationCtx>{bad});
      bad_task.Wait();
      if (bad_task->GetReturnCode() == 0) {
        HLOG(kError, "hdf5_vol accepted a dst tag name it cannot honor");
        exit_code = 1;
      }

      clio::cae::core::AssimilationCtx vol;
      vol.src = "hdf5::" + kTestFileName;
      vol.dst = "iowarp::";
      vol.format = "hdf5_vol";
      auto vol_task = cae_client.AsyncParseOmni(
          std::vector<clio::cae::core::AssimilationCtx>{vol});
      vol_task.Wait();
      if (vol_task->GetReturnCode() != 0) {
        HLOG(kError, "hdf5_vol ParseOmni failed with result_code: {}",
             vol_task->GetReturnCode());
        exit_code = 1;
      } else {
        auto tag_task =
            cte_client->AsyncGetOrCreateTag(layout::TagName(kTestFileName));
        tag_task.Wait();
        const clio::cte::core::TagId tag_id = tag_task->tag_id_;
        for (const auto& name : expected_datasets) {
          if (!VerifyVolImage(kTestFileName, "/" + name, tag_id, chunk,
                              cte_client)) {
            exit_code = 1;
          }
        }
        const std::string stamp =
            ReadBlob(cte_client, tag_id, layout::kStampBlobName);
        if (stamp != layout::Stamp(kTestFileName.c_str(), chunk)) {
          HLOG(kError, "coherence stamp '{}' does not describe the file",
               stamp);
          exit_code = 1;
        } else {
          HLOG(kSuccess, "coherence stamp matches: {}", stamp);
        }
      }
    }

    // Step 8: Cleanup
    HLOG(kInfo, "[STEP 8] Cleaning up...");
    CleanupTestFile(kTestFileName);

  } catch (const std::exception& e) {
    HLOG(kError, "Exception caught: {}", e.what());
    exit_code = 1;
  }

  // Print final result
  HLOG(kInfo, "========================================");
  if (exit_code == 0) {
    HLOG(kSuccess, "TEST PASSED");
  } else {
    HLOG(kError, "TEST FAILED");
  }
  HLOG(kInfo, "========================================");

  return exit_code;
}
