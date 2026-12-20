import React, { useState, useEffect, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { 
  Tag, 
  Layers, 
  ShieldCheck, 
  AlertTriangle, 
  Info, 
  CheckCircle2, 
  Activity,
  Sliders,
  Sparkles,
  HelpCircle,
  ZoomIn,
  ZoomOut,
  RotateCcw,
  Grid,
  RefreshCw,
  Image as ImageIcon,
  CheckSquare,
  Square,
  Play
} from 'lucide-react';
import { DEFAULT_EXTRACTION_CONFIG } from '../config/defaults';
import { apiService } from '../services/api';
import { useProject } from '../context/ProjectContext';
import AnalysisRequiredGate from '../components/AnalysisRequiredGate';
import ModuleSwitcher from '../components/ModuleSwitcher';

interface ClassifiedScene {
  imageId: string;
  imageName: string;
  jobId: string;
  summary: any;
  geojsonData: any;
}

export default function RoadClassification() {
  const navigate = useNavigate();
  const { activeProject } = useProject();

  // Multi-image selection states
  const [selectedImageIds, setSelectedImageIds] = useState<Set<string>>(new Set());
  const [classifiedScenes, setClassifiedScenes] = useState<ClassifiedScene[]>([]);
  const [activeSceneIdx, setActiveSceneIdx] = useState<number>(0);

  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Centralized Threshold Configurations
  const [arterialWidth, setArterialWidth] = useState(12.0);
  const [collectorWidth, setCollectorWidth] = useState(8.0);
  const [localWidth, setLocalWidth] = useState(5.0);
  const [arterialCurvature, setArterialCurvature] = useState(0.15);
  const [roughnessThreshold, setRoughnessThreshold] = useState(0.45);
  const [showThresholdConfigs, setShowThresholdConfigs] = useState(false);

  // Class filters
  const [visibleClasses, setVisibleClasses] = useState({
    arterial: true,
    collector: true,
    local: true,
    minor: true
  });

  // Quality filters
  const [visibleQuality, setVisibleQuality] = useState({
    high: true,
    moderate: true,
    review: true
  });

  // Map viewport states
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [cursorCoords, setCursorCoords] = useState({ x: 0, y: 0, lat: '0 px', lng: '0 px' });

  const containerRef = useRef<HTMLDivElement>(null);

  // Pre-select project images when project changes
  useEffect(() => {
    if (activeProject && activeProject.images.length > 0) {
      setSelectedImageIds(new Set(activeProject.images.map(img => img.id)));
      
      // Auto-load any ready scenes
      const readyImages = activeProject.images.filter(img => img.has_analysis && img.analysis_job_id);
      if (readyImages.length > 0 && classifiedScenes.length === 0) {
        handleClassifySelected(readyImages);
      }
    } else {
      setSelectedImageIds(new Set());
      setClassifiedScenes([]);
    }
  }, [activeProject?.id]);

  const handleToggleImage = (id: string) => {
    setSelectedImageIds(prev => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleSelectAll = () => {
    if (!activeProject) return;
    if (selectedImageIds.size === activeProject.images.length) {
      setSelectedImageIds(new Set());
    } else {
      setSelectedImageIds(new Set(activeProject.images.map(img => img.id)));
    }
  };

  const handleClassifySelected = async (customImages?: any[]) => {
    const imagesToProcess = customImages || (activeProject?.images.filter(img => selectedImageIds.has(img.id)) || []);
    if (imagesToProcess.length === 0) {
      setErrorMsg("Please select at least 1 image from the project.");
      return;
    }

    setIsLoading(true);
    setErrorMsg(null);

    try {
      const scenes: ClassifiedScene[] = [];
      for (const img of imagesToProcess) {
        let jobId = img.analysis_job_id;
        
        // If not yet analyzed, run analysis first
        if (!jobId && activeProject) {
          const res = await apiService.analyzeProjectImages(activeProject.id, [img.id], DEFAULT_EXTRACTION_CONFIG);
          if (res.results && res.results.length > 0) {
            jobId = res.results[0].job_id;
          }
        }

        if (jobId) {
          const summary = await apiService.runClassification(
            jobId,
            arterialWidth,
            collectorWidth,
            localWidth,
            arterialCurvature,
            roughnessThreshold
          );

          let geojsonData = null;
          try {
            const url = apiService.getLayerUrl(jobId, 'geojson');
            const res = await fetch(url);
            if (res.ok) {
              geojsonData = await res.json();
            }
          } catch (e) {
            console.warn("Could not load geojson:", e);
          }

          scenes.push({
            imageId: img.id,
            imageName: img.name,
            jobId,
            summary,
            geojsonData
          });
        }
      }

      if (scenes.length > 0) {
        setClassifiedScenes(scenes);
        setActiveSceneIdx(0);
      } else {
        setErrorMsg("Could not compute road classifications for selected images.");
      }
    } catch (err: any) {
      console.error("Classification error:", err);
      setErrorMsg(err.message || "Road classification failed.");
    } finally {
      setIsLoading(false);
    }
  };

  const activeScene: ClassifiedScene | null = 
    classifiedScenes.length > 0 && activeSceneIdx < classifiedScenes.length
      ? classifiedScenes[activeSceneIdx]
      : null;

  const activeProjectImage = activeProject?.images.find(img => img.id === activeScene?.imageId);
  const sceneWidth = activeProjectImage?.width || 1024;
  const sceneHeight = activeProjectImage?.height || 1024;

  const activeResult = activeScene?.summary;
  const geojsonData = activeScene?.geojsonData;

  // Map panning/zooming controls
  const handleMouseDown = (e: React.MouseEvent) => {
    if ((e.target as HTMLElement).closest('button') || (e.target as HTMLElement).closest('select') || (e.target as HTMLElement).closest('input')) return;
    setIsDragging(true);
    setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (isDragging) {
      setPan({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
    }
    if (containerRef.current) {
      const rect = containerRef.current.getBoundingClientRect();
      const x = Math.round((e.clientX - rect.left - pan.x) / zoom);
      const y = Math.round((e.clientY - rect.top - pan.y) / zoom);
      setCursorCoords({
        x: Math.max(0, Math.min(sceneWidth, x)),
        y: Math.max(0, Math.min(sceneHeight, y)),
        lat: `${x} px`,
        lng: `${y} px`
      });
    }
  };

  const handleMouseUp = () => setIsDragging(false);

  const handleZoom = (direction: 'in' | 'out') => {
    setZoom((z) => {
      const step = 0.25;
      return direction === 'in' ? Math.min(3.5, z + step) : Math.max(0.5, z - step);
    });
  };

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const getClassColor = (roadClass: string) => {
    switch (roadClass) {
      case 'Primary Arterial': return '#3b82f6';
      case 'Secondary Collector': return '#10b981';
      case 'Local Road': return '#f59e0b';
      case 'Minor / Unpaved': return '#6b7280';
      default: return '#10b981';
    }
  };

  const getQualityColor = (tier: string) => {
    switch (tier) {
      case 'High Quality': return '#10b981';
      case 'Moderate': return '#f59e0b';
      case 'Requires Review': return '#ef4444';
      default: return '#9ca3af';
    }
  };

  const features = geojsonData?.features || [];

  return (
    <AnalysisRequiredGate moduleName="Road Classification">
    <div className="h-screen overflow-hidden flex bg-[#070a0e]">
      {/* LEFT SIDEBAR: Multi-Image Selection & Classification Settings */}
      <div className="w-84 border-r border-[#1f242c] bg-[#0b0f14]/60 flex flex-col justify-between overflow-y-auto shrink-0 p-5 space-y-5">
        <div className="space-y-4">
          <div className="flex items-center justify-between gap-2 mb-2">
            <button 
              onClick={() => navigate('/analysis')}
              className="flex items-center gap-1.5 text-gray-400 hover:text-white text-xs font-semibold font-mono transition-colors cursor-pointer"
            >
              ← BACK TO ANALYSIS
            </button>
            <ModuleSwitcher />
          </div>
          {/* Header */}
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <div className="p-1.5 bg-emerald-500/10 rounded-md border border-emerald-500/20 text-emerald-400">
                <Tag className="h-4 w-4" />
              </div>
              <h2 className="text-xs font-semibold text-white tracking-wider font-mono uppercase">
                Road Classification
              </h2>
            </div>
          </div>

          {/* Step 1: Project Images Checklist */}
          <div className="space-y-2 border-t border-gray-800/60 pt-3">
            <div className="flex items-center justify-between">
              <span className="text-[10px] text-emerald-400 font-bold uppercase tracking-wider font-mono">
                Select Scenes to Classify
              </span>
              {activeProject && activeProject.images.length > 0 && (
                <button
                  onClick={handleSelectAll}
                  className="text-[10px] text-emerald-400 hover:text-emerald-300 font-semibold cursor-pointer"
                >
                  {selectedImageIds.size === activeProject.images.length ? 'Deselect All' : 'Select All'}
                </button>
              )}
            </div>

            {activeProject && activeProject.images.length > 0 ? (
              <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
                {activeProject.images.map((img) => {
                  const isChecked = selectedImageIds.has(img.id);
                  return (
                    <div
                      key={img.id}
                      onClick={() => handleToggleImage(img.id)}
                      className={`flex items-center justify-between p-2.5 rounded border transition-all cursor-pointer ${
                        isChecked 
                          ? 'bg-emerald-500/10 border-emerald-500/40 text-white' 
                          : 'bg-gray-900/40 border-[#1f242c] text-gray-400 hover:border-gray-700'
                      }`}
                    >
                      <div className="flex items-center gap-2.5 min-w-0">
                        {isChecked ? (
                          <CheckSquare className="h-4 w-4 text-emerald-400 shrink-0" />
                        ) : (
                          <Square className="h-4 w-4 text-gray-500 shrink-0" />
                        )}
                        <div className="truncate">
                          <div className="text-xs font-medium truncate">{img.name}</div>
                          <div className="text-[9px] text-gray-500 font-mono">
                            {img.width}×{img.height} • {img.fileSize}
                          </div>
                        </div>
                      </div>

                      {img.has_analysis && (
                        <span className="text-[9px] bg-emerald-500/20 text-emerald-400 px-1.5 py-0.5 rounded font-mono shrink-0">
                          Ready
                        </span>
                      )}
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="p-3 bg-gray-900/30 border border-[#1f242c] rounded text-center text-xs text-gray-500">
                No images in active project.
              </div>
            )}
          </div>

          {/* Classification Layer Filter Toggles */}
          <div className="space-y-2 border-t border-gray-800/60 pt-3">
            <span className="text-[10px] text-gray-400 font-bold uppercase tracking-wider font-mono block">
              Classification Layer Filter
            </span>
            <div className="grid grid-cols-2 gap-1.5 text-[11px] font-mono">
              <button
                onClick={() => setVisibleClasses(v => ({ ...v, arterial: !v.arterial }))}
                className={`px-2 py-1.5 rounded border flex items-center gap-1.5 transition-colors cursor-pointer ${
                  visibleClasses.arterial ? 'bg-blue-500/15 border-blue-500/40 text-blue-400' : 'bg-gray-900 border-[#1f242c] text-gray-600'
                }`}
              >
                <div className="h-2 w-2 rounded-full bg-blue-500" />
                <span>Arterial</span>
              </button>

              <button
                onClick={() => setVisibleClasses(v => ({ ...v, collector: !v.collector }))}
                className={`px-2 py-1.5 rounded border flex items-center gap-1.5 transition-colors cursor-pointer ${
                  visibleClasses.collector ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-400' : 'bg-gray-900 border-[#1f242c] text-gray-600'
                }`}
              >
                <div className="h-2 w-2 rounded-full bg-emerald-500" />
                <span>Collector</span>
              </button>

              <button
                onClick={() => setVisibleClasses(v => ({ ...v, local: !v.local }))}
                className={`px-2 py-1.5 rounded border flex items-center gap-1.5 transition-colors cursor-pointer ${
                  visibleClasses.local ? 'bg-amber-500/15 border-amber-500/40 text-amber-400' : 'bg-gray-900 border-[#1f242c] text-gray-600'
                }`}
              >
                <div className="h-2 w-2 rounded-full bg-amber-500" />
                <span>Local</span>
              </button>

              <button
                onClick={() => setVisibleClasses(v => ({ ...v, minor: !v.minor }))}
                className={`px-2 py-1.5 rounded border flex items-center gap-1.5 transition-colors cursor-pointer ${
                  visibleClasses.minor ? 'bg-gray-500/15 border-gray-500/40 text-gray-400' : 'bg-gray-900 border-[#1f242c] text-gray-600'
                }`}
              >
                <div className="h-2 w-2 rounded-full bg-gray-500" />
                <span>Minor</span>
              </button>
            </div>
          </div>
        </div>

        {/* Action Button */}
        <div className="pt-3 border-t border-[#1f242c]">
          <button
            onClick={() => handleClassifySelected()}
            disabled={isLoading || selectedImageIds.size === 0}
            className="w-full flex items-center justify-center gap-2 py-2.5 bg-emerald-500 hover:bg-emerald-600 disabled:bg-gray-800 disabled:text-gray-500 text-[#070a0e] font-bold rounded text-xs tracking-wider uppercase transition-all shadow-md cursor-pointer"
          >
            <Play className="h-4 w-4 fill-current" />
            <span>{isLoading ? 'Classifying...' : `Classify Selected Roads (${selectedImageIds.size})`}</span>
          </button>
        </div>
      </div>

      {/* CENTER PANEL: Classification SVG Vector Map with Multi-Image Tabs */}
      <div className="flex-1 flex flex-col bg-[#070a0e] overflow-hidden relative">
        {/* Top Multi-Image Result Tabs */}
        {classifiedScenes.length > 0 && (
          <div className="h-12 border-b border-[#1f242c] bg-[#0b0f14] flex items-center px-4 gap-2 overflow-x-auto shrink-0 z-10">
            <span className="text-[10px] font-bold text-gray-500 uppercase tracking-widest font-mono mr-2 shrink-0">
              Classified Scenes:
            </span>
            {classifiedScenes.map((scene, idx) => {
              const isActive = idx === activeSceneIdx;
              return (
                <button
                  key={scene.jobId}
                  onClick={() => setActiveSceneIdx(idx)}
                  className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all cursor-pointer shrink-0 ${
                    isActive 
                      ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/50 shadow-sm' 
                      : 'bg-gray-900/60 text-gray-400 hover:bg-gray-800 hover:text-white border border-[#1f242c]'
                  }`}
                >
                  <ImageIcon className={`h-3.5 w-3.5 ${isActive ? 'text-emerald-400' : 'text-gray-500'}`} />
                  <span className="truncate max-w-[140px]">{scene.imageName}</span>
                </button>
              );
            })}
          </div>
        )}

        {/* Map Canvas */}
        <div 
          ref={containerRef}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
          className="flex-1 relative overflow-hidden bg-[#070a0e] select-none cursor-crosshair"
        >
          {errorMsg && (
            <div className="absolute top-4 left-4 right-4 z-30 p-3 bg-red-500/10 border border-red-500/30 text-red-400 text-xs rounded flex items-center justify-between">
              <span>{errorMsg}</span>
              <button onClick={() => setErrorMsg(null)} className="font-bold">×</button>
            </div>
          )}

          {activeScene ? (
            <>
              {/* Satellite Background */}
              <img 
                src={apiService.getLayerUrl(activeScene.jobId, 'original')}
                alt="Scene Imagery"
                className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                style={{
                  transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                  transformOrigin: 'center center',
                  transition: isDragging ? 'none' : 'transform 0.1s ease-out'
                }}
              />

              {/* Classification Vector Overlay */}
              <svg 
                viewBox="0 0 1024 1024"
                className="absolute inset-0 w-full h-full pointer-events-none"
                style={{
                  transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                  transformOrigin: 'center center',
                  transition: isDragging ? 'none' : 'transform 0.1s ease-out'
                }}
              >
                {features.map((feat: any, idx: number) => {
                  if (feat.geometry?.type !== 'LineString') return null;
                  const roadClass = feat.properties?.road_class || 'Local Road';
                  const isVisible = 
                    (roadClass === 'Primary Arterial' && visibleClasses.arterial) ||
                    (roadClass === 'Secondary Collector' && visibleClasses.collector) ||
                    (roadClass === 'Local Road' && visibleClasses.local) ||
                    (roadClass === 'Minor / Unpaved' && visibleClasses.minor);
                  
                  if (!isVisible) return null;

                  const color = getClassColor(roadClass);
                  const coords = feat.geometry.coordinates;
                  const pathD = coords.map((c: any, i: number) => `${i === 0 ? 'M' : 'L'} ${c[0]} ${c[1]}`).join(' ');

                  return (
                    <path
                      key={idx}
                      d={pathD}
                      stroke={color}
                      strokeWidth={roadClass === 'Primary Arterial' ? 4 : roadClass === 'Secondary Collector' ? 3 : 2}
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      fill="none"
                      opacity={0.9}
                    />
                  );
                })}
              </svg>
            </>
          ) : (
            <div className="flex flex-col items-center justify-center text-center p-8 text-gray-500 h-full">
              <Tag className="h-10 w-10 text-gray-600 mb-3" />
              <h3 className="text-sm font-semibold text-white mb-1">Road Classification Engine</h3>
              <p className="text-xs max-w-sm">
                Select project images on the left and click "Classify Selected Roads" to compute arterial and collector breakdowns.
              </p>
            </div>
          )}

          {/* Zoom / Navigation Controls */}
          <div className="absolute top-4 right-4 flex flex-col gap-1 bg-[#0b0f14]/80 backdrop-blur border border-[#1f242c] p-1 rounded-lg z-20">
            <button onClick={() => handleZoom('in')} className="p-2 hover:bg-gray-800 rounded text-gray-300">
              <ZoomIn className="h-4 w-4" />
            </button>
            <button onClick={() => handleZoom('out')} className="p-2 hover:bg-gray-800 rounded text-gray-300">
              <ZoomOut className="h-4 w-4" />
            </button>
            <button onClick={resetView} className="p-2 hover:bg-gray-800 rounded text-gray-300">
              <RotateCcw className="h-4 w-4" />
            </button>
          </div>
        </div>
      </div>

      {/* RIGHT SIDEBAR: Classification Telemetry Breakdown */}
      <div className="w-80 border-l border-[#1f242c] bg-[#0b0f14]/60 flex flex-col justify-between p-5 shrink-0 overflow-y-auto space-y-4">
        {activeResult ? (
          <div className="space-y-4">
            <div>
              <span className="text-[10px] font-bold tracking-widest text-emerald-400 font-mono uppercase">
                SCENE CLASSIFICATION
              </span>
              <h2 className="text-sm font-bold text-white mt-1 truncate">{activeScene?.imageName}</h2>
              <div className="text-[10px] text-gray-400 font-mono mt-0.5">
                Total Segments: {activeResult.classificationStats?.totalSegments || activeResult.networkSummary?.roadSegments?.value || 0}
              </div>
            </div>

            {/* Classification Distribution Cards */}
            <div className="space-y-2">
              <span className="text-[10px] font-bold text-gray-400 uppercase tracking-wider font-mono block">
                Road Tier Distribution
              </span>
              {activeResult.classificationStats?.distribution ? (
                Object.entries(activeResult.classificationStats.distribution).map(([cls, stat]: [string, any]) => (
                  <div key={cls} className="p-2.5 rounded bg-gray-900/50 border border-[#1f242c] space-y-1">
                    <div className="flex items-center justify-between text-xs font-semibold">
                      <span className="flex items-center gap-1.5" style={{ color: getClassColor(cls) }}>
                        <span className="h-2 w-2 rounded-full" style={{ backgroundColor: getClassColor(cls) }} />
                        {cls}
                      </span>
                      <span className="font-mono text-white">{stat.lengthKm} km</span>
                    </div>
                    <div className="flex justify-between text-[10px] text-gray-500 font-mono">
                      <span>{stat.count} segments</span>
                      <span>{stat.percentage}%</span>
                    </div>
                  </div>
                ))
              ) : (
                <div className="text-xs text-gray-500">Distribution calculating...</div>
              )}
            </div>

            {/* Quality Tier Breakdown */}
            {activeResult.classificationStats?.qualityBreakdown && (
              <div className="space-y-2">
                <span className="text-[10px] font-bold text-gray-400 uppercase tracking-wider font-mono block">
                  Surface Quality Tiers
                </span>
                <div className="grid grid-cols-3 gap-1.5 text-center">
                  {Object.entries(activeResult.classificationStats.qualityBreakdown).map(([tier, qstat]: [string, any]) => (
                    <div key={tier} className="p-2 rounded bg-gray-900/40 border border-[#1f242c]">
                      <span className="text-[9px] font-bold uppercase block" style={{ color: getQualityColor(tier) }}>
                        {tier.split(' ')[0]}
                      </span>
                      <span className="text-sm font-bold font-mono text-white mt-0.5 block">{qstat.count}</span>
                      <span className="text-[9px] text-gray-500 font-mono">{qstat.percentage}%</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="flex-1 flex flex-col items-center justify-center text-center p-4 text-gray-500 text-xs">
            <Info className="h-6 w-6 mb-2 text-gray-600" />
            <p>No classification telemetry available.</p>
            <p className="text-[10px] text-gray-600 mt-1">Select and classify project scenes to view metrics.</p>
          </div>
        )}
      </div>
    </div>
    </AnalysisRequiredGate>
  );
}
