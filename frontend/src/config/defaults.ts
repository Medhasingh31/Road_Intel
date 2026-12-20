import { ExtractionConfig } from '../types';

export const DEFAULT_EXTRACTION_CONFIG: ExtractionConfig = {
  threshold: 0.38,
  closingRadius: 6,
  minObjectSize: 50,
  bridgeKernelSize: 5,
  imageSize: 512,
  useModel: true,
};
