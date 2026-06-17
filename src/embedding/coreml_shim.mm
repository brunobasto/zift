// Objective-C++ shim: run a compiled CoreML embedding model on the Apple
// Neural Engine. Exposes a tiny C ABI consumed by src/embedding/coreml.rs.
//
// The CoreML model has fixed input shape [batch, seq] (int32 input_ids +
// attention_mask) and emits a [batch, dim] float32 "embedding" output with
// mean-pooling + L2 normalization already baked into the graph.

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#include <string.h>

extern "C" void *zift_cml_load(const char *path) {
  @autoreleasepool {
    NSString *p = [NSString stringWithUTF8String:path];
    NSURL *url = [NSURL fileURLWithPath:p];
    MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    NSError *err = nil;
    MLModel *model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
    if (!model) {
      NSLog(@"zift_cml_load failed: %@", err);
      return NULL;
    }
    return (void *)CFBridgingRetain(model);
  }
}

// Returns 0 on success. `out` receives batch*dim float32 values (row-major).
extern "C" int zift_cml_embed(void *handle, const int32_t *ids,
                              const int32_t *mask, int batch, int seq,
                              float *out, int dim) {
  @autoreleasepool {
    MLModel *model = (__bridge MLModel *)handle;
    NSError *err = nil;
    NSArray<NSNumber *> *shape = @[ @(batch), @(seq) ];

    MLMultiArray *idArr = [[MLMultiArray alloc] initWithShape:shape
                                                     dataType:MLMultiArrayDataTypeInt32
                                                        error:&err];
    MLMultiArray *mkArr = [[MLMultiArray alloc] initWithShape:shape
                                                     dataType:MLMultiArrayDataTypeInt32
                                                        error:&err];
    if (!idArr || !mkArr) {
      return -1;
    }
    memcpy(idArr.dataPointer, ids, sizeof(int32_t) * (size_t)batch * (size_t)seq);
    memcpy(mkArr.dataPointer, mask, sizeof(int32_t) * (size_t)batch * (size_t)seq);

    MLDictionaryFeatureProvider *input = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{@"input_ids" : idArr, @"attention_mask" : mkArr}
                     error:&err];
    if (!input) {
      return -2;
    }

    id<MLFeatureProvider> output = [model predictionFromFeatures:input error:&err];
    if (!output) {
      NSLog(@"zift_cml_embed predict failed: %@", err);
      return -3;
    }

    MLMultiArray *emb = [output featureValueForName:@"embedding"].multiArrayValue;
    if (!emb) {
      return -4;
    }
    memcpy(out, emb.dataPointer, sizeof(float) * (size_t)batch * (size_t)dim);
    return 0;
  }
}

extern "C" void zift_cml_free(void *handle) {
  if (handle) {
    CFBridgingRelease(handle);
  }
}
