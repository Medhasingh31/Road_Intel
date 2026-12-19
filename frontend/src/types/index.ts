export interface ExtractionConfig {
  threshold: number;
  closingRadius: number;
  minObjectSize: number;
  bridgeKernelSize: number;
  imageSize: number;
  useModel: boolean;
  georefBounds?: [number, number, number, number];
  georefCrs?: string;
  gsdMPerPx?: number;
}

export interface NetworkMetrics {
  totalRoadLength?: {
    value: number;
    unit: string;
  };
  roadSegments?: {
    value: number;
    unit: string;
  };
  intersections?: {
    value: number;
    unit: string;
  };
  connectedComponents?: {
    value: number;
    unit: string;
  };
  avgSegmentLength?: {
    value: number;
    unit: string;
  };
  connectivity?: string;
  overallConfidence?: string;
}

export interface PipelineStage {
  id: string;
  name: string;
  status: 'idle' | 'processing' | 'completed' | 'failed';
  label: string;
}

export interface FlaggedIssue {
  id: string;
  description: string;
  reference: string;
  category: string;
  coords: { x: number; y: number };
  latLng: string;
  confidence: number;
}

export interface ReviewItem {
  id: string;
  description: string;
  reference: string;
  category: string;
  coords: { x: number; y: number };
  latLng: string;
  confidence: number;
  reviewed?: boolean;
}

export interface AnalysisResult {
  projectId: string;
  projectName: string;
  location: string;
  analysisDate: string;
  status: string;
  imageYear: string;
  resolution: string;
  fileName: string;
  fileSize: string;
  networkSummary: NetworkMetrics;
  geometry: {
    totalRoadLength: string;
    avgSegmentLength: string;
    geometryIssues: number;
    roadContinuity: string;
  };
  topology: {
    intersections: number;
    deadEnds: number;
    connectedComponents: number;
    disconnectedSegments: number;
    topologyIssues: number;
  };
  healthMetrics: {
    [key: string]: {
      value: number;
      label: string;
      status: string;
    };
  };
  confidenceBreakdown: {
    high: number;
    mid: number;
    low: number;
  };
  flaggedIssues: FlaggedIssue[];
  reviewItems?: ReviewItem[];
  coordinateSpace?: 'pixel' | 'world' | 'geographic';
  georeferenced?: boolean;
  imageSize?: { width: number; height: number };
  georeference?: {
    coordinate_space?: string;
    crs?: string | null;
    transform?: number[] | null;
    bounds?: number[] | null;
  };
}

export interface PotentialRoute {
  id: string | number;
  lengthPixels: number;
  lengthMeters: number;
  confidence: number;
  status: 'Potential New Route' | 'Potentially Unmapped Route';
  connectionInfo: string;
  sourceNode?: number;
  targetNode?: number;
  coordinates?: number[][];
}

export interface FeasibleRoute {
  id: number;
  route_id: number;
  route_type: 'existing' | 'eco_new' | 'alternative';
  title: string;
  badge: string;
  description: string;
  coordinates: number[][];
  length_meters: number;
  length_km: number;
  tree_preservation_pct: number;
  buildings_affected: number;
  environmental_rating: string;
  feasibility_status: string;
  existing_overlap?: number;
  novel_length_meters?: number;
  overlap_length_meters?: number;
  overlap_percentage?: number;
  score: number;
}

export interface ProjectImage {
  id: string;
  name: string;
  filename: string;
  url: string;
  local_path?: string;
  width: number;
  height: number;
  fileSize: string;
  uploaded_at: string;
  analysis_job_id?: string | null;
  analysis_date?: string | null;
  has_analysis?: boolean;
}

export interface Project {
  id: string;
  name: string;
  studyArea: string;
  description?: string;
  created_at: string;
  updated_at: string;
  images: ProjectImage[];
}

export interface ProjectAnalysisResultItem {
  image_id: string;
  image_name: string;
  job_id: string;
  analysis: AnalysisResult;
}


