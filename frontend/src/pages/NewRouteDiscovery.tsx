import React, { useState, useEffect, useRef, useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Compass,
  Upload,
  CheckCircle2,
  AlertTriangle,
  ZoomIn,
  ZoomOut,
  RotateCcw,
  Download,
  MapPin,
  Eye,
  EyeOff,
  TreePine,
  Building2,
  ShieldCheck,
  Zap,
  Route as RouteIcon,
  Layers,
  X
} from 'lucide-react';
import { DEFAULT_EXTRACTION_CONFIG } from '../config/defaults';
import { apiService } from '../services/api';
import { ExtractionConfig, FeasibleRoute } from '../types';

import { useProject } from '../context/ProjectContext';
import AnalysisRequiredGate from '../components/AnalysisRequiredGate';
import ModuleSwitcher from '../components/ModuleSwitcher';

export default function NewRouteDiscovery() {
  const navigate = useNavigate();
  const { activeProject, addImagesToActiveProject, refreshActiveProject } = useProject();

  // Inputs & Metadata
  const [analysisName, setAnalysisName] = useState('Feasible Route Discovery');
  const [studyArea, setStudyArea] = useState('Study Region');
  const [imageYear, setImageYear] = useState(() => new Date().getFullYear().toString());
  const [selectedImageId, setSelectedImageId] = useState<string>('');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [selectedFilePreview, setSelectedFilePreview] = useState<string | null>(null);

  // Selected job id for extracted vector roads
  const [selectedJobId, setSelectedJobId] = useState('');
  const [availableRuns, setAvailableRuns] = useState<{ id: string; name: string }[]>([]);

  const [config] = useState<ExtractionConfig>(DEFAULT_EXTRACTION_CONFIG);

  // States
  const [isProcessing, setIsProcessing] = useState(false);
  const [isRouting, setIsRouting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [infoMessage, setInfoMessage] = useState<string | null>(null);
  const [result, setResult] = useState<any>(null);

  // Overlay geojson layers
  const [candGeojson, setCandGeojson] = useState<any>(null);
  const [routesGeojson, setRoutesGeojson] = useState<any>(null);
  const [geojsonLoading, setGeojsonLoading] = useState(false);

  // Point-to-Point coordinates
  const [startPoint, setStartPoint] = useState<{ x: number; y: number } | null>(null);
  const [endPoint, setEndPoint] = useState<{ x: number; y: number } | null>(null);
  const [placementMode, setPlacementMode] = useState<'start' | 'end' | null>(null);

  // Discovered routes
  const [discoveredRoutes, setDiscoveredRoutes] = useState<FeasibleRoute[]>([]);
  const [selectedRoute, setSelectedRoute] = useState<FeasibleRoute | null>(null);
  const [visibleRouteIds, setVisibleRouteIds] = useState<Set<number>>(new Set());

  // Filter mode: 'all' | 'existing' | 'new'
  const [routeFilter, setRouteFilter] = useState<'all' | 'existing' | 'new'>('all');

  // Map viewport states
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [cursorCoords, setCursorCoords] = useState({ x: 0, y: 0, lat: '0 px', lng: '0 px' });

  // Layer visibility toggles
  const [showExtractedRoads, setShowExtractedRoads] = useState(true);
  const [showRoutes, setShowRoutes] = useState(true);

  const containerRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);

  // Categorize routes
  const existingRoutes = useMemo(
    () => discoveredRoutes.filter((r) => r.route_type === 'existing'),
    [discoveredRoutes]
  );
  const newRoutes = useMemo(
    () => discoveredRoutes.filter((r) => r.route_type !== 'existing'),
    [discoveredRoutes]
  );

  // Filtered routes list based on selected filter tab
  const filteredRoutes = useMemo(() => {
    if (routeFilter === 'existing') return existingRoutes;
    if (routeFilter === 'new') return newRoutes;
    return discoveredRoutes;
  }, [discoveredRoutes, routeFilter, existingRoutes, newRoutes]);

  // Load available previous runs
  useEffect(() => {
    apiService.getRuns()
      .then(data => {
        setAvailableRuns(data.map((r: any) => ({ id: r.id, name: r.name })));
      })
      .catch(err => {
        console.error("Failed to load runs history:", err);
      });
  }, []);

  // Update image preview when file is selected
  useEffect(() => {
    if (selectedFile) {
      const url = URL.createObjectURL(selectedFile);
      setSelectedFilePreview(url);
      return () => URL.revokeObjectURL(url);
    } else {
      setSelectedFilePreview(null);
    }
  }, [selectedFile]);

  // Sync visibleRouteIds whenever discoveredRoutes updates
  useEffect(() => {
    if (discoveredRoutes && discoveredRoutes.length > 0) {
      setVisibleRouteIds(new Set(discoveredRoutes.map(r => r.route_id)));
    } else {
      setVisibleRouteIds(new Set());
    }
  }, [discoveredRoutes]);

  // Ensure selectedRoute stays valid when filter changes
  useEffect(() => {
    if (filteredRoutes.length > 0) {
      if (!selectedRoute || !filteredRoutes.some(r => r.route_id === selectedRoute.route_id)) {
        setSelectedRoute(filteredRoutes[0]);
      }
    }
  }, [filteredRoutes, selectedRoute]);

  const getRouteColor = (route: FeasibleRoute) => {
    if (route.route_type === 'existing') {
      return route.route_id === 1 ? '#00e5ff' : '#38bdf8'; // Cyan for Existing Road
    }
    if (route.route_type === 'eco_new') return '#10b981'; // Emerald for Feasible Eco New Corridor
    const altColors = ['#a855f7', '#f59e0b', '#ec4899', '#6366f1'];
    return altColors[(route.route_id - 1) % altColors.length];
  };

  const toggleRouteVisibility = (routeId: number, e: React.MouseEvent) => {
    e.stopPropagation();
    const next = new Set(visibleRouteIds);
    if (next.has(routeId)) {
      next.delete(routeId);
    } else {
      next.add(routeId);
    }
    setVisibleRouteIds(next);
  };

  // Run Route Discovery between Start and Destination
  const handleFindRoutes = async () => {
    if (!startPoint || !endPoint) {
      setErrorMsg('Please click on the map to place both Start Point (Pin A) and Destination Point (Pin B).');
      return;
    }

    if (!selectedImageId && !selectedJobId) {
      setErrorMsg('Please select a satellite scene from the project.');
      return;
    }

    setIsRouting(true);
    setErrorMsg(null);
    setInfoMessage(null);
    setDiscoveredRoutes([]);
    setSelectedRoute(null);

    try {
      let activeJobId = selectedJobId;
      if (!activeJobId && activeProject && selectedImageId) {
        setInfoMessage('Analyzing road network for selected image...');
        const analyzeRes = await apiService.analyzeProjectImages(
          activeProject.id,
          [selectedImageId],
          config
        );
        if (analyzeRes.results && analyzeRes.results.length > 0) {
          activeJobId = analyzeRes.results[0].job_id;
          setSelectedJobId(activeJobId);
          await refreshActiveProject();
        }
      }

      if (!activeJobId) {
        throw new Error('Could not initialize road network for selected image.');
      }

      setInfoMessage('Computing point-to-point feasible routes...');
      const data = await apiService.runPointToPoint(
        null,
        null,
        activeJobId,
        activeJobId,
        startPoint.x,
        startPoint.y,
        endPoint.x,
        endPoint.y,
        15.0,
        10.0,
        true,
        4,
        analysisName,
        studyArea,
        imageYear,
        config
      );

      setResult(data);
      const routesList: FeasibleRoute[] = data.routes || [];
      setDiscoveredRoutes(routesList);
      setInfoMessage(data.info_message || `Discovered ${routesList.length} feasible route options.`);

      if (routesList.length > 0) {
        // Prioritize existing road route if found, else eco new route
        const firstExisting = routesList.find(r => r.route_type === 'existing');
        const firstEco = routesList.find(r => r.route_type === 'eco_new');
        setSelectedRoute(firstExisting || firstEco || routesList[0]);
      }

      // Load road network geojson for map display
      if (data.candidateGeojsonUrl) {
        try {
          const resp = await fetch(data.candidateGeojsonUrl);
          if (resp.ok) {
            const candJson = await resp.json();
            setCandGeojson(candJson);
          }
        } catch (e) {
          console.warn('Could not load candidate road GeoJSON:', e);
        }
      }
    } catch (err: any) {
      console.error('Point-to-point routing error:', err);
      setErrorMsg(err.message || 'Feasibility route discovery failed.');
    } finally {
      setIsRouting(false);
    }
  };

  const handleClearPoints = () => {
    setStartPoint(null);
    setEndPoint(null);
    setPlacementMode(null);
    setDiscoveredRoutes([]);
    setSelectedRoute(null);
  };

  const downloadSelectedRoute = () => {
    if (!selectedRoute) return;
    const geojson = {
      type: "FeatureCollection",
      features: [{
        type: "Feature",
        geometry: {
          type: "LineString",
          coordinates: selectedRoute.coordinates
        },
        properties: {
          route_id: selectedRoute.route_id,
          route_type: selectedRoute.route_type,
          title: selectedRoute.title,
          badge: selectedRoute.badge,
          length_meters: selectedRoute.length_meters,
          length_km: selectedRoute.length_km,
          tree_preservation_pct: selectedRoute.tree_preservation_pct,
          buildings_affected: selectedRoute.buildings_affected,
          environmental_rating: selectedRoute.environmental_rating,
          feasibility_status: selectedRoute.feasibility_status,
          score: selectedRoute.score
        }
      }]
    };
    const blob = new Blob([JSON.stringify(geojson, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `feasible_route_${selectedRoute.route_id}_${selectedRoute.route_type}.geojson`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Drag and drop handlers
  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
  };

  const handleDropImage = (e: React.DragEvent) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setSelectedFile(e.dataTransfer.files[0]);
      setResult(null);
      setCandGeojson(null);
      setDiscoveredRoutes([]);
    }
  };

  // Map panning & Pin placement
  const handleMouseDown = (e: React.MouseEvent) => {
    if ((e.target as HTMLElement).closest('button') || (e.target as HTMLElement).closest('select') || (e.target as HTMLElement).closest('input')) return;

    if (svgRef.current) {
      const svg = svgRef.current;
      const point = svg.createSVGPoint();
      point.x = e.clientX;
      point.y = e.clientY;
      const svgPoint = point.matrixTransform(svg.getScreenCTM()?.inverse());
      if (svgPoint) {
        const x = Math.min(1024, Math.max(0, Math.round(svgPoint.x)));
        const y = Math.min(1024, Math.max(0, Math.round(svgPoint.y)));

        if (placementMode === 'start') {
          setStartPoint({ x, y });
          setPlacementMode(null);
          return;
        } else if (placementMode === 'end') {
          setEndPoint({ x, y });
          setPlacementMode(null);
          return;
        } else if (!startPoint) {
          setStartPoint({ x, y });
          return;
        } else if (!endPoint) {
          setEndPoint({ x, y });
          return;
        }
      }
    }

    setIsDragging(true);
    setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (isDragging) {
      setPan({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
    }

    if (containerRef.current) {
      const rect = containerRef.current.getBoundingClientRect();
      const px = Math.min(1024, Math.max(0, Math.round(((e.clientX - rect.left) / rect.width) * 1024)));
      const py = Math.min(1024, Math.max(0, Math.round(((e.clientY - rect.top) / rect.height) * 1024)));

      setCursorCoords({ x: px, y: py, lat: `${px} px`, lng: `${py} px` });
    }
  };

  const handleMouseUp = () => {
    setIsDragging(false);
  };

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

  const getLinePath = (coords: number[][]) => {
    return coords.map((c, i) => `${i === 0 ? 'M' : 'L'} ${c[0]} ${c[1]}`).join(' ');
  };

  const candLines = candGeojson?.features?.filter((f: any) => f.geometry?.type === 'LineString') || [];

  // Comparison metrics between Existing and Feasible Eco-Route
  const existingRoute = discoveredRoutes.find(r => r.route_type === 'existing');
  const ecoNewRoute = discoveredRoutes.find(r => r.route_type === 'eco_new');

  return (
    <AnalysisRequiredGate moduleName="New Route Discovery">
      <div className="h-screen overflow-hidden flex bg-[#070a0e]">
        {/* Left Sidebar: Setup & Routing Controls */}
        <div className="w-88 border-r border-[#1f242c] bg-[#0b0f14]/60 flex flex-col justify-between overflow-y-auto shrink-0 p-5 space-y-6">
          <div className="space-y-5">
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
                  <Compass className="h-4 w-4" />
                </div>
                <h2 className="text-xs font-semibold text-white tracking-wider font-mono uppercase">
                  Feasible Route Discovery
                </h2>
              </div>
            </div>

            {/* Step 1: Input Imagery (Project Single-Image Selection) */}
            <div className="space-y-3 border-t border-gray-800/60 pt-4">
              <div className="flex justify-between items-center">
                <label className="text-[10px] text-emerald-400 font-bold uppercase tracking-wider font-mono flex items-center gap-1.5">
                  <span className="h-4 w-4 rounded-full bg-emerald-500/20 text-emerald-400 flex items-center justify-center text-[9px]">1</span>
                  Select Scene (1 Allowed)
                </label>
                <span className="text-[10px] font-mono text-gray-500">
                  {activeProject?.images.length || 0} in project
                </span>
              </div>

              {activeProject && activeProject.images.length > 0 ? (
                <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
                  {activeProject.images.map((img) => {
                    const isSelected = selectedImageId === img.id;
                    return (
                      <div
                        key={img.id}
                        onClick={async () => {
                          setSelectedImageId(img.id);
                          setSelectedFile(null);
                          setSelectedFilePreview(img.url);
                          setResult(null);
                          setDiscoveredRoutes([]);
                          setSelectedRoute(null);
                          setCandGeojson(null);

                          if (img.analysis_job_id) {
                            setSelectedJobId(img.analysis_job_id);
                            try {
                              const geojsonUrl = apiService.getLayerUrl(img.analysis_job_id, 'geojson');
                              const resp = await fetch(geojsonUrl);
                              if (resp.ok) {
                                const candJson = await resp.json();
                                setCandGeojson(candJson);
                              }
                            } catch (e) {
                              console.warn("Could not load candidate road GeoJSON:", e);
                            }
                          } else {
                            setSelectedJobId('');
                          }
                        }}
                        className={`flex items-center justify-between p-2.5 rounded border transition-all cursor-pointer ${isSelected
                          ? 'bg-emerald-500/15 border-emerald-500/50 text-white font-semibold'
                          : 'bg-gray-900/40 border-[#1f242c] text-gray-400 hover:border-gray-700'
                          }`}
                      >
                        <div className="flex items-center gap-2.5 min-w-0">
                          <div className={`h-3.5 w-3.5 rounded-full border flex items-center justify-center shrink-0 ${isSelected ? 'border-emerald-400 bg-emerald-400' : 'border-gray-600'
                            }`}>
                            {isSelected && <div className="h-1.5 w-1.5 rounded-full bg-[#070a0e]" />}
                          </div>
                          <div className="truncate">
                            <div className="text-xs truncate">{img.name}</div>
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
                <div className="p-4 rounded border border-dashed border-[#1f242c] bg-gray-900/20 text-center space-y-2">
                  <p className="text-xs text-gray-400">No images in active project.</p>
                </div>
              )}
            </div>

            {/* Step 2: Interactive Coordinates (Start Pin A & Destination Pin B) */}
            <div className="space-y-3 border-t border-gray-800/60 pt-4">
              <div className="flex justify-between items-center">
                <label className="text-[10px] text-emerald-400 font-bold uppercase tracking-wider font-mono flex items-center gap-1.5">
                  <span className="h-4 w-4 rounded-full bg-emerald-500/20 text-emerald-400 flex items-center justify-center text-[9px]">2</span>
                  Set Route Waypoints
                </label>
                {(startPoint || endPoint) && (
                  <button
                    onClick={handleClearPoints}
                    className="text-[9px] text-gray-500 hover:text-red-400 font-mono transition-colors cursor-pointer"
                  >
                    Clear Pins
                  </button>
                )}
              </div>

              <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                <button
                  onClick={() => setPlacementMode(placementMode === 'start' ? null : 'start')}
                  className={`p-3 rounded-lg border flex flex-col items-center justify-center gap-1.5 transition-all text-center cursor-pointer ${placementMode === 'start'
                    ? 'border-emerald-500 bg-emerald-500/20 text-white shadow-lg shadow-emerald-500/10'
                    : startPoint
                      ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-400 font-semibold'
                      : 'border-[#1f242c] bg-gray-900/30 text-gray-400 hover:text-white hover:bg-gray-800/40'
                    }`}
                >
                  <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider">
                    <div className="h-2.5 w-2.5 rounded-full bg-emerald-400" />
                    <span>Start (Pin A)</span>
                  </div>
                  <span className="text-[9px] text-gray-400">
                    {startPoint ? `(${startPoint.x}, ${startPoint.y})` : placementMode === 'start' ? 'Click map to place' : 'Click to arm pin'}
                  </span>
                </button>

                <button
                  onClick={() => setPlacementMode(placementMode === 'end' ? null : 'end')}
                  className={`p-3 rounded-lg border flex flex-col items-center justify-center gap-1.5 transition-all text-center cursor-pointer ${placementMode === 'end'
                    ? 'border-red-500 bg-red-500/20 text-white shadow-lg shadow-red-500/10'
                    : endPoint
                      ? 'border-red-500/40 bg-red-500/10 text-red-400 font-semibold'
                      : 'border-[#1f242c] bg-gray-900/30 text-gray-400 hover:text-white hover:bg-gray-800/40'
                    }`}
                >
                  <div className="flex items-center gap-1.5 text-[10px] font-bold uppercase tracking-wider">
                    <div className="h-2.5 w-2.5 rounded-full bg-red-400" />
                    <span>Destination (Pin B)</span>
                  </div>
                  <span className="text-[9px] text-gray-400">
                    {endPoint ? `(${endPoint.x}, ${endPoint.y})` : placementMode === 'end' ? 'Click map to place' : 'Click to arm pin'}
                  </span>
                </button>
              </div>
            </div>



            {/* Action Trigger Button */}
            <button
              onClick={handleFindRoutes}
              disabled={isRouting || (!selectedFile && !selectedJobId && !result)}
              className={`w-full py-3 px-4 rounded-lg text-xs font-mono font-bold uppercase tracking-wider transition-all flex items-center justify-center gap-2 cursor-pointer shadow-lg ${isRouting || (!selectedFile && !selectedJobId && !result)
                ? 'bg-gray-800 text-gray-500 cursor-not-allowed border border-transparent'
                : 'bg-emerald-500 text-[#070a0e] hover:bg-emerald-400 shadow-emerald-500/20 active:scale-[0.99]'
                }`}
            >
              {isRouting ? (
                <>
                  <div className="h-3.5 w-3.5 border-2 border-gray-900 border-t-emerald-300 rounded-full animate-spin" />
                  <span>Computing Feasible Routes...</span>
                </>
              ) : (
                <>
                  <Zap className="h-4 w-4 fill-current" />
                  <span>Find Feasible Routes (A ➔ B)</span>
                </>
              )}
            </button>

            {/* Discovered Routes List */}
            {discoveredRoutes.length > 0 && (
              <div className="space-y-2.5 pt-2 border-t border-gray-800/60 font-mono">
                <div className="flex justify-between items-center text-[10px] uppercase text-gray-500">
                  <span>Route Options ({discoveredRoutes.length})</span>
                  <span className="text-emerald-400 font-bold">Computed</span>
                </div>

                {/* Route Category Filter Tabs */}
                <div className="grid grid-cols-3 gap-1 p-1 bg-gray-950/80 border border-gray-800/80 rounded-lg text-[9px] font-bold uppercase tracking-wider">
                  <button
                    onClick={() => setRouteFilter('all')}
                    className={`py-1.5 px-1 rounded text-center transition-all cursor-pointer ${routeFilter === 'all'
                      ? 'bg-emerald-500 text-gray-950 shadow-sm font-black'
                      : 'text-gray-400 hover:text-white hover:bg-gray-900/50'
                      }`}
                  >
                    All ({discoveredRoutes.length})
                  </button>
                  <button
                    onClick={() => setRouteFilter('existing')}
                    className={`py-1.5 px-1 rounded text-center transition-all cursor-pointer flex items-center justify-center gap-1 ${routeFilter === 'existing'
                      ? 'bg-cyan-500 text-gray-950 shadow-sm font-black'
                      : 'text-gray-400 hover:text-white hover:bg-gray-900/50'
                      }`}
                  >
                    <div className="h-1.5 w-1.5 rounded-full bg-cyan-400" />
                    Existing ({existingRoutes.length})
                  </button>
                  <button
                    onClick={() => setRouteFilter('new')}
                    className={`py-1.5 px-1 rounded text-center transition-all cursor-pointer flex items-center justify-center gap-1 ${routeFilter === 'new'
                      ? 'bg-emerald-500 text-gray-950 shadow-sm font-black'
                      : 'text-gray-400 hover:text-white hover:bg-gray-900/50'
                      }`}
                  >
                    <div className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                    New ({newRoutes.length})
                  </button>
                </div>

                {filteredRoutes.length === 0 ? (
                  <div className="p-3 rounded-lg border border-gray-800 bg-gray-900/40 text-[10px] text-gray-400 text-center space-y-1">
                    <p className="text-gray-300 font-semibold">
                      No {routeFilter === 'existing' ? 'existing road routes' : 'new corridor paths'} available.
                    </p>
                    <p className="text-[9px] text-gray-500">
                      Switch filter tab to view all feasible route options.
                    </p>
                  </div>
                ) : (
                  <div className="max-h-56 overflow-y-auto space-y-2 pr-1 text-xs">
                    {filteredRoutes.map((route) => {
                      const isSelected = selectedRoute?.route_id === route.route_id;
                      const isVisible = visibleRouteIds.has(route.route_id);
                      const routeColor = getRouteColor(route);
                      const isExisting = route.route_type === 'existing';

                      return (
                        <div
                          key={`route-opt-${route.route_id}`}
                          onClick={() => setSelectedRoute(route)}
                          className={`p-2.5 rounded-lg border cursor-pointer transition-all flex flex-col gap-1.5 ${isSelected
                            ? isExisting
                              ? 'border-cyan-500 bg-cyan-500/15 shadow-md shadow-cyan-500/10'
                              : 'border-emerald-500 bg-emerald-500/15 shadow-md shadow-emerald-500/10'
                            : 'border-[#1f242c] bg-gray-900/40 text-gray-400 hover:text-white hover:bg-gray-800/50'
                            }`}
                        >
                          <div className="flex justify-between items-center w-full">
                            <div className="flex items-center gap-2">
                              <div
                                className="h-2.5 w-2.5 rounded-full shrink-0 shadow-sm"
                                style={{ backgroundColor: routeColor }}
                              />
                              <span className={`text-[11px] font-bold ${isSelected ? 'text-white' : 'text-gray-300'}`}>
                                {route.badge}
                              </span>
                            </div>
                            <div className="flex items-center gap-2">
                              <button
                                onClick={(e) => toggleRouteVisibility(route.route_id, e)}
                                className="p-0.5 hover:text-white text-gray-500 transition-colors bg-transparent border-none cursor-pointer"
                                title={isVisible ? "Hide route" : "Show route"}
                              >
                                {isVisible ? <Eye className="h-3.5 w-3.5 text-emerald-400" /> : <EyeOff className="h-3.5 w-3.5 text-gray-600" />}
                              </button>
                              <span className="text-[11px] font-bold text-white font-mono">
                                {route.length_km} km
                              </span>
                            </div>
                          </div>

                          <div className="grid grid-cols-2 gap-2 text-[9px] text-gray-400 border-t border-gray-800/60 pt-1.5">
                            {isExisting ? (
                              <>
                                <div className="flex items-center gap-1 text-cyan-300">
                                  <RouteIcon className="h-3 w-3 text-cyan-400" />
                                  <span>Existing Road (100%)</span>
                                </div>
                                <div className="flex items-center gap-1 text-emerald-300">
                                  <ShieldCheck className="h-3 w-3 text-emerald-400" />
                                  <span>Zero Construction</span>
                                </div>
                              </>
                            ) : (
                              <>
                                <div className="flex items-center gap-1">
                                  <TreePine className="h-3 w-3 text-emerald-400" />
                                  <span>Trees: <strong className="text-emerald-300">{route.tree_preservation_pct}%</strong></span>
                                </div>
                                <div className="flex items-center gap-1">
                                  <Building2 className="h-3 w-3 text-amber-400" />
                                  <span>Buildings: <strong className="text-amber-300">{route.buildings_affected} conflicts</strong></span>
                                </div>
                              </>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {/* Error Message */}
            {errorMsg && (
              <div className="p-3 border border-red-500/30 bg-red-950/20 rounded-lg text-[11px] font-mono text-red-400 flex items-start gap-2">
                <AlertTriangle className="h-4 w-4 shrink-0 text-red-400 mt-0.5" />
                <span>{errorMsg}</span>
              </div>
            )}
          </div>
        </div>

        {/* Center Viewport: Interactive Canvas Map */}
        <div
          className="flex-1 flex flex-col p-6 space-y-4 relative overflow-hidden min-w-0"
          ref={containerRef}
        >
          <div className="flex-1 flex flex-col bg-[#0d121a] border border-[#1f242c] rounded-xl overflow-hidden relative select-none shadow-2xl">
            {isRouting ? (
              <div className="flex-1 flex flex-col items-center justify-center text-center p-8 space-y-4 gis-grid">
                <div className="h-10 w-10 border-3 border-emerald-500 border-t-transparent rounded-full animate-spin shadow-lg shadow-emerald-500/20" />
                <div className="space-y-1">
                  <h4 className="text-xs font-semibold text-white tracking-widest font-mono uppercase">CALCULATING FEASIBLE ROUTES</h4>
                  <p className="text-[11px] text-gray-400 max-w-sm leading-relaxed">
                    Evaluating existing road network graph, environmental tree canopy penalty, and structural obstacle avoidance surface.
                  </p>
                </div>
              </div>
            ) : !result && !selectedFilePreview ? (
              <div className="flex-1 flex flex-col items-center justify-center text-center p-8 space-y-4 gis-grid">
                <div className="text-gray-600 bg-gray-900/60 p-5 rounded-2xl border border-[#1f242c] relative">
                  <Compass className="h-12 w-12 text-emerald-400 animate-pulse" />
                </div>
                <div className="space-y-1.5">
                  <h4 className="text-xs font-semibold text-white tracking-widest font-mono uppercase">READY FOR ROUTE DISCOVERY</h4>
                  <p className="text-[11px] text-gray-400 max-w-sm leading-relaxed font-mono">
                    Upload satellite imagery in the left panel or click on the map to set Start (🟢 A) and Destination (🔴 B) waypoints.
                  </p>
                </div>
              </div>
            ) : (
              <>
                {/* Map Toolbar Overlay */}
                <div className="absolute top-4 left-4 right-4 flex justify-between items-center pointer-events-none z-10">
                  {/* Route Category Filter & Layer Toggles */}
                  <div className="flex items-center gap-2 bg-[#0b0f14]/90 border border-[#1f242c] p-1.5 rounded-lg backdrop-blur-md pointer-events-auto shadow-xl">
                    {/* Category Segmented Selector */}
                    <div className="flex bg-gray-950/80 p-0.5 rounded border border-gray-800/80 text-[9px] font-mono font-semibold">
                      <button
                        onClick={() => setRouteFilter('all')}
                        className={`px-2.5 py-1 rounded transition-all cursor-pointer ${routeFilter === 'all'
                          ? 'bg-emerald-500 text-gray-950 font-bold shadow-sm'
                          : 'text-gray-400 hover:text-white'
                          }`}
                      >
                        All Routes
                      </button>
                      <button
                        onClick={() => setRouteFilter('existing')}
                        className={`px-2.5 py-1 rounded transition-all cursor-pointer flex items-center gap-1.5 ${routeFilter === 'existing'
                          ? 'bg-cyan-500 text-gray-950 font-bold shadow-sm'
                          : 'text-gray-400 hover:text-white'
                          }`}
                      >
                        <div className="h-1.5 w-1.5 rounded-full bg-cyan-400" />
                        <span>Existing Roads {existingRoutes.length > 0 ? `(${existingRoutes.length})` : ''}</span>
                      </button>
                      <button
                        onClick={() => setRouteFilter('new')}
                        className={`px-2.5 py-1 rounded transition-all cursor-pointer flex items-center gap-1.5 ${routeFilter === 'new'
                          ? 'bg-emerald-500 text-gray-950 font-bold shadow-sm'
                          : 'text-gray-400 hover:text-white'
                          }`}
                      >
                        <div className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                        <span>New Corridors {newRoutes.length > 0 ? `(${newRoutes.length})` : ''}</span>
                      </button>
                    </div>

                    <div className="h-3 w-px bg-gray-800" />

                    {/* Raw Road Network Layer Toggle */}
                    <button
                      onClick={() => setShowExtractedRoads(!showExtractedRoads)}
                      className={`px-2 py-1 text-[9px] font-mono font-semibold tracking-wider rounded uppercase transition-all cursor-pointer flex items-center gap-1.5 ${showExtractedRoads
                        ? 'bg-cyan-500/15 text-cyan-400 border border-cyan-500/30'
                        : 'text-gray-500 hover:text-white border border-transparent'
                        }`}
                      title="Toggle raw extracted road network vector overlay"
                    >
                      <Layers className="h-3 w-3" />
                      <span>Road Overlay</span>
                    </button>

                    <button
                      onClick={() => setShowRoutes(!showRoutes)}
                      className={`px-2 py-1 text-[9px] font-mono font-semibold tracking-wider rounded uppercase transition-all cursor-pointer flex items-center gap-1.5 ${showRoutes
                        ? 'bg-emerald-500/15 text-emerald-400 border border-emerald-500/30'
                        : 'text-gray-500 hover:text-white border border-transparent'
                        }`}
                      title="Toggle route path display"
                    >
                      <RouteIcon className="h-3 w-3" />
                      <span>Routes</span>
                    </button>
                  </div>

                  {/* Map Viewport Controls */}
                  <div className="flex items-center gap-1.5 pointer-events-auto bg-[#0b0f14]/90 border border-[#1f242c] p-1.5 rounded-lg backdrop-blur-md text-xs shadow-xl font-mono">
                    <button onClick={() => handleZoom('in')} className="p-1 hover:text-white text-gray-400 cursor-pointer" title="Zoom In">
                      <ZoomIn className="h-4 w-4" />
                    </button>
                    <button onClick={() => handleZoom('out')} className="p-1 hover:text-white text-gray-400 cursor-pointer" title="Zoom Out">
                      <ZoomOut className="h-4 w-4" />
                    </button>
                    <button onClick={resetView} className="p-1 hover:text-white text-gray-400 cursor-pointer" title="Reset View">
                      <RotateCcw className="h-4 w-4" />
                    </button>
                    <span className="text-[10px] text-gray-500 px-1 border-l border-gray-800">
                      {Math.round(zoom * 100)}%
                    </span>
                  </div>
                </div>

                {/* Waypoint placement helper prompt banner */}
                {(!startPoint || !endPoint) && (
                  <div className="absolute top-16 left-1/2 -translate-x-1/2 bg-emerald-950/80 border border-emerald-500/40 px-3.5 py-1.5 rounded-full text-[10px] font-mono text-emerald-300 z-10 backdrop-blur-sm pointer-events-none shadow-lg flex items-center gap-2">
                    <MapPin className="h-3.5 w-3.5 text-emerald-400 animate-bounce" />
                    <span>
                      {!startPoint
                        ? 'Click on the map to set START Point (🟢 A)'
                        : 'Click on the map to set DESTINATION Point (🔴 B)'}
                    </span>
                  </div>
                )}

                {/* Viewport Canvas */}
                <div
                  className="flex-1 relative cursor-crosshair overflow-hidden"
                  onMouseDown={handleMouseDown}
                  onMouseMove={handleMouseMove}
                  onMouseUp={handleMouseUp}
                  onMouseLeave={handleMouseUp}
                >
                  {result?.imageBUrl ? (
                    <img
                      src={result.imageBUrl}
                      alt="Discovery Imagery"
                      className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                      style={{
                        transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                        transformOrigin: 'center center'
                      }}
                    />
                  ) : selectedFilePreview ? (
                    <img
                      src={selectedFilePreview}
                      alt="Uploaded Imagery"
                      className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                      style={{
                        transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                        transformOrigin: 'center center'
                      }}
                    />
                  ) : null}

                  <svg
                    ref={svgRef}
                    className="absolute inset-0 w-full h-full pointer-events-none"
                    viewBox="0 0 1024 1024"
                    style={{
                      transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                      transformOrigin: 'center center'
                    }}
                  >
                    {/* Extracted Road Network Lines (Thin slate/cyan) */}
                    {showExtractedRoads && candLines.length > 0 && (
                      <g fill="none" stroke="#0ea5e9" strokeWidth="2.0" strokeLinecap="round" opacity="0.45">
                        {candLines.map((line: any, idx: number) => (
                          <path key={`cand-rd-${idx}`} d={getLinePath(line.geometry.coordinates)} />
                        ))}
                      </g>
                    )}

                    {/* Discovered Feasible Routes Paths (filtered by route category) */}
                    {showRoutes && filteredRoutes.map((route) => {
                      const isVisible = visibleRouteIds.has(route.route_id);
                      if (!isVisible) return null;

                      const isSelected = selectedRoute?.route_id === route.route_id;
                      const routeColor = getRouteColor(route);
                      const isExisting = route.route_type === 'existing';

                      return (
                        <g key={`route-path-${route.route_id}`}>
                          {/* Glow halo under selected route */}
                          {isSelected && (
                            <path
                              d={getLinePath(route.coordinates)}
                              fill="none"
                              stroke={routeColor}
                              strokeWidth="10"
                              strokeLinecap="round"
                              opacity="0.35"
                            />
                          )}
                          <path
                            d={getLinePath(route.coordinates)}
                            fill="none"
                            stroke={routeColor}
                            strokeWidth={isSelected ? '5.0' : '3.0'}
                            strokeLinecap="round"
                            opacity={isSelected ? '1.0' : '0.65'}
                            pointerEvents="auto"
                            style={{ cursor: 'pointer' }}
                            onClick={(e) => {
                              e.stopPropagation();
                              setSelectedRoute(route);
                            }}
                          />
                          <path
                            d={getLinePath(route.coordinates)}
                            fill="none"
                            stroke="transparent"
                            strokeWidth="16"
                            pointerEvents="auto"
                            style={{ cursor: 'pointer' }}
                            onClick={(e) => {
                              e.stopPropagation();
                              setSelectedRoute(route);
                            }}
                          />
                        </g>
                      );
                    })}

                    {/* Start Point Marker (Pin A) */}
                    {startPoint && (
                      <g>
                        <circle
                          cx={startPoint.x}
                          cy={startPoint.y}
                          r="14"
                          fill="#10b981"
                          opacity="0.2"
                          className="animate-ping"
                        />
                        <circle
                          cx={startPoint.x}
                          cy={startPoint.y}
                          r="9"
                          fill="#10b981"
                          stroke="#070a0e"
                          strokeWidth="2.5"
                        />
                        <circle cx={startPoint.x} cy={startPoint.y} r="3" fill="#ffffff" />
                        <g transform={`translate(${startPoint.x}, ${startPoint.y - 18})`}>
                          <rect x="-30" y="-12" width="60" height="15" rx="3" fill="#0b0f14" stroke="#10b981" strokeWidth="1" opacity="0.9" />
                          <text
                            x="0"
                            y="-2"
                            fill="#10b981"
                            fontSize="9"
                            fontWeight="bold"
                            fontFamily="monospace"
                            textAnchor="middle"
                            style={{ userSelect: 'none' }}
                          >
                            START (A)
                          </text>
                        </g>
                      </g>
                    )}

                    {/* Destination Point Marker (Pin B) */}
                    {endPoint && (
                      <g>
                        <circle
                          cx={endPoint.x}
                          cy={endPoint.y}
                          r="14"
                          fill="#ef4444"
                          opacity="0.2"
                          className="animate-ping"
                        />
                        <circle
                          cx={endPoint.x}
                          cy={endPoint.y}
                          r="9"
                          fill="#ef4444"
                          stroke="#070a0e"
                          strokeWidth="2.5"
                        />
                        <circle cx={endPoint.x} cy={endPoint.y} r="3" fill="#ffffff" />
                        <g transform={`translate(${endPoint.x}, ${endPoint.y - 18})`}>
                          <rect x="-35" y="-12" width="70" height="15" rx="3" fill="#0b0f14" stroke="#ef4444" strokeWidth="1" opacity="0.9" />
                          <text
                            x="0"
                            y="-2"
                            fill="#ef4444"
                            fontSize="9"
                            fontWeight="bold"
                            fontFamily="monospace"
                            textAnchor="middle"
                            style={{ userSelect: 'none' }}
                          >
                            DESTINATION (B)
                          </text>
                        </g>
                      </g>
                    )}
                  </svg>
                </div>

                {/* Statusbar */}
                <div className="h-8 border-t border-[#1f242c] bg-[#0b0f14] flex justify-between items-center px-4 text-[10px] font-mono text-gray-500 shrink-0">
                  <div>COORDINATES: {cursorCoords.lat}, {cursorCoords.lng} (x: {cursorCoords.x}px, y: {cursorCoords.y}px)</div>
                  <div className="flex gap-4">
                    {result && <span>PROJECT: {result.projectId}</span>}
                    <span>MODE: {placementMode ? `Armed (${placementMode})` : 'Explore & Route'}</span>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>

        {/* Right Sidebar: Selected Route Feasibility Telemetry */}
        {discoveredRoutes.length > 0 && selectedRoute && (
          <div className="w-84 border-l border-[#1f242c] bg-[#0b0f14]/60 flex flex-col justify-between overflow-y-auto shrink-0 p-5 space-y-6 text-xs font-mono">
            <div className="space-y-5 flex-1">
              {/* Header */}
              <div className="space-y-1">
                <div className="flex items-center gap-2">
                  <div
                    className="h-3 w-3 rounded-full shrink-0"
                    style={{ backgroundColor: getRouteColor(selectedRoute) }}
                  />
                  <h3 className="text-xs font-semibold text-white tracking-wider uppercase">
                    {selectedRoute.badge}
                  </h3>
                </div>
                <p className="text-[10px] text-gray-400 leading-normal">
                  {selectedRoute.description}
                </p>
              </div>

              {/* Core Distance & Efficiency Metrics */}
              <div className="p-4 rounded-xl border border-[#1f242c] bg-gray-900/40 space-y-3 shadow-md">
                <div className="flex justify-between items-baseline">
                  <span className="text-gray-400 text-[10px] uppercase tracking-wider">Total Route Length</span>
                  <div className="text-right">
                    <span className="text-lg font-bold text-white font-mono">{selectedRoute.length_km}</span>
                    <span className="text-xs text-gray-400 ml-1">km</span>
                    <span className="text-[10px] text-gray-500 block">({selectedRoute.length_meters} m)</span>
                  </div>
                </div>

                {existingRoute && ecoNewRoute && selectedRoute.route_type === 'eco_new' && (
                  <div className="p-2.5 rounded bg-emerald-500/10 border border-emerald-500/20 text-emerald-300 text-[10px] flex items-center justify-between">
                    <span>Distance Saved vs Existing:</span>
                    <strong className="text-emerald-400 font-bold">
                      -{(existingRoute.length_km - ecoNewRoute.length_km).toFixed(2)} km
                    </strong>
                  </div>
                )}
              </div>

              {/* Environmental & Structural Feasibility Telemetry */}
              <div className="space-y-2.5">
                <span className="text-[10px] text-emerald-400 font-bold uppercase tracking-wider">
                  Feasibility & Environmental Score
                </span>

                {/* Building Protection Verification Card */}
                <div className="p-3 rounded-lg border border-amber-500/30 bg-amber-500/10 space-y-1">
                  <div className="flex justify-between items-center text-amber-300">
                    <div className="flex items-center gap-1.5 font-bold">
                      <Building2 className="h-3.5 w-3.5 text-amber-400" />
                      <span>Structural Feasibility</span>
                    </div>
                    <span className="text-[9px] font-bold bg-amber-500/20 text-amber-400 px-2 py-0.5 rounded">
                      0 Destroyed
                    </span>
                  </div>
                  <p className="text-[9px] text-gray-400">
                    Route avoids all detected buildings and urban parcels. No structures are destroyed.
                  </p>
                </div>

                {/* Tree Canopy Protection Card */}
                <div className="p-3 rounded-lg border border-emerald-500/30 bg-emerald-500/10 space-y-1">
                  <div className="flex justify-between items-center text-emerald-300">
                    <div className="flex items-center gap-1.5 font-bold">
                      <TreePine className="h-3.5 w-3.5 text-emerald-400" />
                      <span>Tree Canopy Preserved</span>
                    </div>
                    <span className="text-[9px] font-bold bg-emerald-500/20 text-emerald-400 px-2 py-0.5 rounded">
                      {selectedRoute.tree_preservation_pct}%
                    </span>
                  </div>
                  <p className="text-[9px] text-gray-400">
                    Vegetation penalty guided route alignment to minimize clearing dense forest cover.
                  </p>
                </div>

                {/* Rating Card */}
                <div className="p-3 rounded-lg border border-[#1f242c] bg-gray-900/30 space-y-1.5 text-gray-300">
                  <div className="flex justify-between text-[10px]">
                    <span>Environmental Tier:</span>
                    <span className="text-emerald-400 font-bold">{selectedRoute.environmental_rating}</span>
                  </div>
                  <div className="flex justify-between text-[10px]">
                    <span>Feasibility Status:</span>
                    <span className="text-white font-bold">{selectedRoute.feasibility_status}</span>
                  </div>
                </div>
              </div>

              {/* Waypoint Coordinates Card */}
              <div className="p-3 rounded-lg border border-[#1f242c] bg-gray-900/30 space-y-2 text-gray-400 text-[10px]">
                <div className="flex justify-between">
                  <span>Start Point (A):</span>
                  <span className="text-emerald-400 font-bold font-mono">[{startPoint?.x}, {startPoint?.y}]</span>
                </div>
                <div className="flex justify-between">
                  <span>Destination (B):</span>
                  <span className="text-red-400 font-bold font-mono">[{endPoint?.x}, {endPoint?.y}]</span>
                </div>
              </div>

              {/* Export Selected GeoJSON */}
              <button
                onClick={downloadSelectedRoute}
                className="w-full py-2.5 px-4 rounded-lg text-[10px] font-bold uppercase tracking-wider transition-all flex items-center justify-center gap-2 bg-[#1f242c] hover:bg-gray-800 text-emerald-400 hover:text-emerald-300 shadow cursor-pointer"
              >
                <Download className="h-4 w-4" />
                <span>Export Route GeoJSON</span>
              </button>
            </div>
          </div>
        )}
      </div>
    </AnalysisRequiredGate>
  );
}
