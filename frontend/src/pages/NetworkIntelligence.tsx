import React, { useState, useEffect, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  GitBranch,
  GitCommit,
  Hash,
  Database,
  Info,
  TrendingUp,
  Activity,
  AlertTriangle,
  ZoomIn,
  ZoomOut,
  RotateCcw,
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

interface IntelligentScene {
  imageId: string;
  imageName: string;
  jobId: string;
  data: any;
  nodes: any[];
  links: any[];
}

export default function NetworkIntelligence() {
  const navigate = useNavigate();
  const { activeProject } = useProject();

  // Multi-image selection states
  const [selectedImageIds, setSelectedImageIds] = useState<Set<string>>(new Set());
  const [intelligentScenes, setIntelligentScenes] = useState<IntelligentScene[]>([]);
  const [activeSceneIdx, setActiveSceneIdx] = useState<number>(0);

  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // SVG Node-link graph states
  const [selectedNode, setSelectedNode] = useState<any>(null);
  const [hoveredNode, setHoveredNode] = useState<any>(null);
  const [draggedNodeId, setDraggedNodeId] = useState<number | null>(null);

  // Zoom/pan on topological SVG graph
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const [panStart, setPanStart] = useState({ x: 0, y: 0 });

  // Background satellite imagery layer controls
  const [showBgImage, setShowBgImage] = useState(true);
  const [bgOpacity, setBgOpacity] = useState(0.7);

  const svgRef = useRef<SVGSVGElement>(null);

  // Pre-select project images when project changes
  useEffect(() => {
    if (activeProject && activeProject.images.length > 0) {
      setSelectedImageIds(new Set(activeProject.images.map(img => img.id)));

      const readyImages = activeProject.images.filter(img => img.has_analysis && img.analysis_job_id);
      if (readyImages.length > 0 && intelligentScenes.length === 0) {
        handleAnalyzeNetwork(readyImages);
      }
    } else {
      setSelectedImageIds(new Set());
      setIntelligentScenes([]);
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

  const buildScaledGraphLayout = (d3Graph: any) => {
    if (!d3Graph || !d3Graph.nodes.length) {
      return { nodes: [], links: [] };
    }

    const w = 1024;
    const h = 1024;
    const padding = 20;

    let minX = Infinity, maxX = -Infinity;
    let minY = Infinity, maxY = -Infinity;

    d3Graph.nodes.forEach((n: any) => {
      if (n.x < minX) minX = n.x;
      if (n.x > maxX) maxX = n.x;
      if (n.y < minY) minY = n.y;
      if (n.y > maxY) maxY = n.y;
    });

    // If nodes are already in 0..1024 space (or 0..W), preserve them directly or scale cleanly
    const isPixelSpace = maxX > 2.0 && maxY > 2.0;

    const scaledNodes = d3Graph.nodes.map((n: any) => {
      let sx = n.x;
      let sy = n.y;
      if (!isPixelSpace) {
        const rangeX = maxX - minX || 1.0;
        const rangeY = maxY - minY || 1.0;
        sx = padding + ((n.x - minX) / rangeX) * (w - 2 * padding);
        sy = padding + ((n.y - minY) / rangeY) * (h - 2 * padding);
      }
      return {
        ...n,
        x: sx,
        y: sy,
        origX: sx,
        origY: sy
      };
    });

    return { nodes: scaledNodes, links: d3Graph.links || [] };
  };

  const handleAnalyzeNetwork = async (customImages?: any[]) => {
    const imagesToProcess = customImages || (activeProject?.images.filter(img => selectedImageIds.has(img.id)) || []);
    if (imagesToProcess.length === 0) {
      setErrorMsg("Please select at least 1 image from the project.");
      return;
    }

    setIsLoading(true);
    setErrorMsg(null);

    try {
      const scenes: IntelligentScene[] = [];
      for (const img of imagesToProcess) {
        let jobId = img.analysis_job_id;

        // If not yet analyzed, run fast analysis first
        if (!jobId && activeProject) {
          const res = await apiService.analyzeProjectImages(activeProject.id, [img.id], DEFAULT_EXTRACTION_CONFIG);
          if (res.results && res.results.length > 0) {
            jobId = res.results[0].job_id;
          }
        }

        if (jobId) {
          const intel = await apiService.getIntelligence(jobId);
          const layout = buildScaledGraphLayout(intel.d3Graph);
          scenes.push({
            imageId: img.id,
            imageName: img.name,
            jobId,
            data: intel,
            nodes: layout.nodes,
            links: layout.links
          });
        }
      }

      if (scenes.length > 0) {
        setIntelligentScenes(scenes);
        setActiveSceneIdx(0);
      } else {
        setErrorMsg("Could not compute network intelligence for selected scenes.");
      }
    } catch (err: any) {
      console.error("Network intelligence error:", err);
      setErrorMsg(err.message || "Failed to analyze network intelligence.");
    } finally {
      setIsLoading(false);
    }
  };

  const activeScene: IntelligentScene | null =
    intelligentScenes.length > 0 && activeSceneIdx < intelligentScenes.length
      ? intelligentScenes[activeSceneIdx]
      : null;

  const intelData = activeScene?.data;
  const nodes = activeScene?.nodes || [];
  const links = activeScene?.links || [];

  // Node Dragging Handlers
  const handleNodeMouseDown = (e: React.MouseEvent, nodeId: number) => {
    e.stopPropagation();
    setDraggedNodeId(nodeId);
  };

  const handleSvgMouseMove = (e: React.MouseEvent) => {
    if (draggedNodeId !== null && svgRef.current && activeScene) {
      const rect = svgRef.current.getBoundingClientRect();
      const cursorX = ((e.clientX - rect.left) / rect.width) * 600;
      const cursorY = ((e.clientY - rect.top) / rect.height) * 400;

      const adjX = (cursorX - pan.x) / zoom;
      const adjY = (cursorY - pan.y) / zoom;

      setIntelligentScenes(prev => prev.map((s, sidx) => {
        if (sidx !== activeSceneIdx) return s;
        return {
          ...s,
          nodes: s.nodes.map(n => n.id === draggedNodeId ? { ...n, x: adjX, y: adjY } : n)
        };
      }));
      return;
    }

    if (isPanning) {
      setPan({
        x: e.clientX - panStart.x,
        y: e.clientY - panStart.y
      });
    }
  };

  const handleSvgMouseUp = () => {
    setDraggedNodeId(null);
    setIsPanning(false);
  };

  const handleSvgMouseDown = (e: React.MouseEvent) => {
    if ((e.target as HTMLElement).tagName === 'circle') return;
    setIsPanning(true);
    setPanStart({
      x: e.clientX - pan.x,
      y: e.clientY - pan.y
    });
  };

  const handleZoom = (dir: 'in' | 'out') => {
    setZoom(z => dir === 'in' ? Math.min(3.0, z + 0.25) : Math.max(0.5, z - 0.25));
  };

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    if (activeScene && activeScene.data?.d3Graph) {
      const layout = buildScaledGraphLayout(activeScene.data.d3Graph);
      setIntelligentScenes(prev => prev.map((s, idx) => idx === activeSceneIdx ? { ...s, nodes: layout.nodes } : s));
    }
  };

  const getNodeColor = (degree: number) => {
    if (degree === 1) return '#ef4444'; // Dead end
    if (degree === 2) return '#10b981'; // Road corridor / straight
    if (degree >= 3) return '#3b82f6'; // Intersection / junction
    return '#9ca3af';
  };

  return (
    <AnalysisRequiredGate moduleName="Network Intelligence">
      <div className="h-screen overflow-hidden flex bg-[#070a0e]">
        {/* LEFT SIDEBAR: Multi-Image Selection & Network Actions */}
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
                  <GitBranch className="h-4 w-4" />
                </div>
                <h2 className="text-xs font-semibold text-white tracking-wider font-mono uppercase">
                  Network Intelligence
                </h2>
              </div>
            </div>

            {/* Project Images Checklist */}
            <div className="space-y-2 border-t border-gray-800/60 pt-3">
              <div className="flex items-center justify-between">
                <span className="text-[10px] text-emerald-400 font-bold uppercase tracking-wider font-mono">
                  Select Scenes to Analyze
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
                        className={`flex items-center justify-between p-2.5 rounded border transition-all cursor-pointer ${isChecked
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

            {/* Node Legend */}
            <div className="p-3 bg-gray-900/40 border border-[#1f242c] rounded-lg space-y-2 text-[11px] font-mono">
              <span className="text-[10px] text-gray-400 uppercase font-bold tracking-wider block">Node Class Legend</span>
              <div className="flex items-center gap-2">
                <div className="h-2.5 w-2.5 rounded-full bg-red-500" />
                <span className="text-gray-300">Degree 1: Dead End Node</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="h-2.5 w-2.5 rounded-full bg-emerald-500" />
                <span className="text-gray-300">Degree 2: Road Segment Waypoint</span>
              </div>
              <div className="flex items-center gap-2">
                <div className="h-2.5 w-2.5 rounded-full bg-blue-500" />
                <span className="text-gray-300">Degree 3+: Junction / Intersection</span>
              </div>
            </div>
          </div>

          {/* Action Button */}
          <div className="pt-3 border-t border-[#1f242c]">
            <button
              onClick={() => handleAnalyzeNetwork()}
              disabled={isLoading || selectedImageIds.size === 0}
              className="w-full flex items-center justify-center gap-2 py-2.5 bg-emerald-500 hover:bg-emerald-600 disabled:bg-gray-800 disabled:text-gray-500 text-[#070a0e] font-bold rounded text-xs tracking-wider uppercase transition-all shadow-md cursor-pointer"
            >
              <Play className="h-4 w-4 fill-current" />
              <span>{isLoading ? 'Analyzing Graph...' : `Analyze Network (${selectedImageIds.size})`}</span>
            </button>
          </div>
        </div>

        {/* CENTER PANEL: Interactive SVG Topology Graph with Multi-Image Tabs */}
        <div className="flex-1 flex flex-col bg-[#070a0e] overflow-hidden relative">
          {/* Top Multi-Image Result Tabs */}
          {intelligentScenes.length > 0 && (
            <div className="h-12 border-b border-[#1f242c] bg-[#0b0f14] flex items-center px-4 gap-2 overflow-x-auto shrink-0 z-10">
              <span className="text-[10px] font-bold text-gray-500 uppercase tracking-widest font-mono mr-2 shrink-0">
                Graph Scenes:
              </span>
              {intelligentScenes.map((scene, idx) => {
                const isActive = idx === activeSceneIdx;
                return (
                  <button
                    key={scene.jobId}
                    onClick={() => setActiveSceneIdx(idx)}
                    className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all cursor-pointer shrink-0 ${isActive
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

          {/* SVG Canvas */}
          <div
            onMouseMove={handleSvgMouseMove}
            onMouseUp={handleSvgMouseUp}
            onMouseDown={handleSvgMouseDown}
            className="flex-1 relative overflow-hidden bg-[#070a0e] flex items-center justify-center cursor-grab active:cursor-grabbing select-none"
          >
            {errorMsg && (
              <div className="absolute top-4 left-4 right-4 z-30 p-3 bg-red-500/10 border border-red-500/30 text-red-400 text-xs rounded flex items-center justify-between">
                <span>{errorMsg}</span>
                <button onClick={() => setErrorMsg(null)} className="font-bold">×</button>
              </div>
            )}

            {activeScene ? (
              <svg
                ref={svgRef}
                viewBox="0 0 1024 1024"
                className="w-full h-full"
              >
                <g
                  transform={`translate(${pan.x}, ${pan.y}) scale(${zoom})`}
                  style={{ transformOrigin: 'center center', transition: isPanning ? 'none' : 'transform 0.1s ease-out' }}
                >
                  {/* Background Satellite Imagery Layer */}
                  {showBgImage && activeScene?.jobId && (
                    <image
                      href={`/static/outputs/${activeScene.jobId}/original_rgb.png`}
                      x="0"
                      y="0"
                      width="1024"
                      height="1024"
                      opacity={bgOpacity}
                      preserveAspectRatio="none"
                    />
                  )}

                  {/* High-Contrast Edges / Links */}
                  {links.map((link: any, idx: number) => {
                    const sourceNode = nodes[link.source] || nodes.find(n => n.id === link.source);
                    const targetNode = nodes[link.target] || nodes.find(n => n.id === link.target);
                    if (!sourceNode || !targetNode) return null;

                    return (
                      <line
                        key={idx}
                        x1={sourceNode.x}
                        y1={sourceNode.y}
                        x2={targetNode.x}
                        y2={targetNode.y}
                        stroke="#10b981"
                        strokeWidth={3}
                        strokeOpacity={0.9}
                        strokeLinecap="round"
                      />
                    );
                  })}

                  {/* Nodes with High-Contrast Outer Glow */}
                  {nodes.map((node: any) => {
                    const isHovered = hoveredNode?.id === node.id;
                    const isSelected = selectedNode?.id === node.id;
                    const color = getNodeColor(node.degree);

                    return (
                      <g
                        key={node.id}
                        onMouseDown={(e) => handleNodeMouseDown(e, node.id)}
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelectedNode(node);
                        }}
                        onMouseEnter={() => setHoveredNode(node)}
                        onMouseLeave={() => setHoveredNode(null)}
                        className="cursor-pointer"
                      >
                        <circle
                          cx={node.x}
                          cy={node.y}
                          r={isSelected ? 9 : isHovered ? 7 : node.degree >= 3 ? 6 : 4.5}
                          fill={color}
                          stroke={isSelected ? '#ffffff' : '#070a0e'}
                          strokeWidth={2}
                        />
                      </g>
                    );
                  })}
                </g>
              </svg>
            ) : (
              <div className="flex flex-col items-center justify-center text-center p-8 text-gray-500">
                <GitBranch className="h-10 w-10 text-gray-600 mb-3" />
                <h3 className="text-sm font-semibold text-white mb-1">Graph Topology Engine</h3>
                <p className="text-xs max-w-sm">
                  Select project images and click "Analyze Network" to generate mathematical graph structures.
                </p>
              </div>
            )}

            {/* Controls: Zoom & Background Image Toggle */}
            <div className="absolute top-4 right-4 flex flex-col gap-1 bg-[#0b0f14]/90 backdrop-blur border border-[#1f242c] p-1.5 rounded-lg z-20 shadow-lg">
              <button
                onClick={() => setShowBgImage(prev => !prev)}
                title={showBgImage ? "Hide Background Imagery" : "Show Background Imagery"}
                className={`p-2 rounded text-xs font-bold font-mono transition-colors flex items-center justify-center ${showBgImage ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40' : 'hover:bg-gray-800 text-gray-400'
                  }`}
              >
                <ImageIcon className="h-4 w-4" />
              </button>
              <div className="h-px bg-gray-800 my-0.5" />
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

        {/* RIGHT SIDEBAR: Mathematical Topology Metrics */}
        <div className="w-80 border-l border-[#1f242c] bg-[#0b0f14]/60 flex flex-col justify-between p-5 shrink-0 overflow-y-auto space-y-4">
          {intelData ? (
            <div className="space-y-4">
              <div>
                <span className="text-[10px] font-bold tracking-widest text-emerald-400 font-mono uppercase">
                  GRAPH METRICS
                </span>
                <h2 className="text-sm font-bold text-white mt-1 truncate">{activeScene?.imageName}</h2>
                <div className="text-[10px] text-gray-400 font-mono mt-0.5">
                  Job ID: {activeScene?.jobId}
                </div>
              </div>

              {/* Metric Tiles */}
              <div className="grid grid-cols-2 gap-2">
                <div className="p-3 bg-gray-900/60 border border-[#1f242c] rounded-lg">
                  <span className="text-[10px] text-gray-400 uppercase tracking-wider block">Nodes</span>
                  <span className="text-lg font-bold text-white font-mono">{intelData.nodes}</span>
                </div>

                <div className="p-3 bg-gray-900/60 border border-[#1f242c] rounded-lg">
                  <span className="text-[10px] text-gray-400 uppercase tracking-wider block">Edges</span>
                  <span className="text-lg font-bold text-white font-mono">{intelData.edges}</span>
                </div>

                <div className="p-3 bg-gray-900/60 border border-[#1f242c] rounded-lg">
                  <span className="text-[10px] text-gray-400 uppercase tracking-wider block">Avg Degree</span>
                  <span className="text-lg font-bold text-emerald-400 font-mono">{intelData.avgDegree}</span>
                </div>

                <div className="p-3 bg-gray-900/60 border border-[#1f242c] rounded-lg">
                  <span className="text-[10px] text-gray-400 uppercase tracking-wider block">Gamma Index</span>
                  <span className="text-lg font-bold text-cyan-400 font-mono">{intelData.connectivityMetric || '—'}</span>
                </div>
              </div>

              {/* Planar Topology Metrics */}
              <div className="p-3 bg-gray-900/40 border border-[#1f242c] rounded-lg space-y-2 text-xs">
                <span className="text-[10px] font-bold text-gray-400 uppercase tracking-wider block font-mono">
                  Topological Nodes
                </span>
                <div className="flex justify-between text-gray-300">
                  <span>Dead Ends (Deg 1):</span>
                  <span className="text-red-400 font-bold font-mono">{intelData.deadEndsCount ?? '—'}</span>
                </div>
                <div className="flex justify-between text-gray-300">
                  <span>Junctions (Deg 3+):</span>
                  <span className="text-blue-400 font-bold font-mono">{intelData.junctionsCount ?? '—'}</span>
                </div>
                <div className="flex justify-between text-gray-300">
                  <span>Connected Components:</span>
                  <span className="text-white font-bold font-mono">{intelData.componentsCount ?? '—'}</span>
                </div>
                <div className="flex justify-between text-gray-300">
                  <span>Max Component Nodes:</span>
                  <span className="text-emerald-400 font-bold font-mono">{intelData.components?.[0]?.count ?? '—'}</span>
                </div>
              </div>

              {/* Selected Node Inspector */}
              {selectedNode && (
                <div className="p-3 bg-emerald-500/10 border border-emerald-500/30 rounded-lg text-xs space-y-1 font-mono">
                  <span className="text-[10px] font-bold text-emerald-400 uppercase block">Selected Node #{selectedNode.id}</span>
                  <div className="flex justify-between text-gray-300">
                    <span>Degree:</span>
                    <span className="text-white font-bold">{selectedNode.degree}</span>
                  </div>
                  <div className="flex justify-between text-gray-300">
                    <span>Component Group:</span>
                    <span className="text-white">{selectedNode.group}</span>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="flex-1 flex flex-col items-center justify-center text-center p-4 text-gray-500 text-xs">
              <Info className="h-6 w-6 mb-2 text-gray-600" />
              <p>No graph metrics available.</p>
              <p className="text-[10px] text-gray-600 mt-1">Run network analysis on selected scenes to inspect metrics.</p>
            </div>
          )}
        </div>
      </div>
    </AnalysisRequiredGate>
  );
}
