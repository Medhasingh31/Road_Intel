import React, { useState, useEffect, useRef } from 'react';
import { useSearchParams, useNavigate } from 'react-router-dom';
import {
  Play,
  Upload,
  Download,
  Cpu,
  Info,
  ChevronRight,
  CheckCircle,
  AlertTriangle,
  Layers,
  Image as ImageIcon,
  CheckSquare,
  Square,
  Plus,
  Trash2,
  FolderOpen,
  ChevronDown,
  Check
} from 'lucide-react';
import ModuleSwitcher from '../components/ModuleSwitcher';
import { DEFAULT_EXTRACTION_CONFIG } from '../config/defaults';
import { apiService } from '../services/api';
import { ExtractionConfig, AnalysisResult, FlaggedIssue, PipelineStage, ProjectAnalysisResultItem } from '../types';
import ImageViewer from '../components/ImageViewer';
import { useProject } from '../context/ProjectContext';

const INITIAL_STAGES: PipelineStage[] = [
  { id: 'input', name: '01 — INPUT', status: 'idle', label: 'Image uploaded and processed' },
  { id: 'segmentation', name: '02 — AI SEGMENTATION', status: 'idle', label: 'U-Net inference model execution' },
  { id: 'raw_mask', name: '03 — RAW MASK', status: 'idle', label: 'Road mask generated' },
  { id: 'mask_repair', name: '04 — MASK REPAIR', status: 'idle', label: 'Morphological repair operations' },
  { id: 'skeletonization', name: '05 — SKELETONIZATION', status: 'idle', label: 'Centerline skeleton extracted' },
  { id: 'geometry', name: '06 — GEOMETRY', status: 'idle', label: 'Road geometry elements generated' },
  { id: 'topology', name: '07 — TOPOLOGY', status: 'idle', label: 'Connectivity structures analyzed' },
  { id: 'graph', name: '08 — GRAPH', status: 'idle', label: 'Formal road graph constructed' },
];

export default function AnalysisWorkspace() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const runIdParam = searchParams.get('runId');
  const {
    projects,
    activeProject,
    selectProject,
    addImagesToActiveProject,
    deleteImageFromActiveProject,
    refreshActiveProject
  } = useProject();

  // Multi-image selection states
  const [selectedImageIds, setSelectedImageIds] = useState<Set<string>>(new Set());
  const [deletingImageId, setDeletingImageId] = useState<string | null>(null);
  const [isUploadingImages, setIsUploadingImages] = useState(false);
  const [isProjectMenuOpen, setIsProjectMenuOpen] = useState(false);

  // Pipeline configurations
  const [config] = useState<ExtractionConfig>(DEFAULT_EXTRACTION_CONFIG);

  // Status & output states
  const [isProcessing, setIsProcessing] = useState(false);
  const [progressStages, setProgressStages] = useState<PipelineStage[]>(INITIAL_STAGES);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Multi-image analysis results
  const [analysisResults, setAnalysisResults] = useState<ProjectAnalysisResultItem[]>([]);
  const [activeResultIdx, setActiveResultIdx] = useState<number>(0);

  const [selectedIssue, setSelectedIssue] = useState<FlaggedIssue | null>(null);
  const [isGeneratingReport, setIsGeneratingReport] = useState(false);
  const [reportError, setReportError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);

  // When activeProject changes, reset stale results and pre-select all project images
  useEffect(() => {
    setAnalysisResults([]);
    setActiveResultIdx(0);
    setSelectedIssue(null);
    setErrorMsg(null);
    setReportError(null);

    if (activeProject && activeProject.images.length > 0) {
      setSelectedImageIds(new Set(activeProject.images.map(img => img.id)));

      // Auto-load pre-analyzed jobs from active project if available
      const preAnalyzed = activeProject.images.filter(img => img.has_analysis && img.analysis_job_id);
      if (preAnalyzed.length > 0) {
        loadPreAnalyzedJobs(preAnalyzed);
      }
    } else {
      setSelectedImageIds(new Set());
    }
  }, [activeProject?.id]);

  // Load single run if runId is in search query
  useEffect(() => {
    if (runIdParam) {
      loadSavedRun(runIdParam);
    }
  }, [runIdParam]);

  const loadPreAnalyzedJobs = async (images: any[]) => {
    try {
      const loaded: ProjectAnalysisResultItem[] = [];
      for (const img of images) {
        if (img.analysis_job_id) {
          try {
            const data = await apiService.getAnalysis(img.analysis_job_id);
            loaded.push({
              image_id: img.id,
              image_name: img.name,
              job_id: img.analysis_job_id,
              analysis: data
            });
          } catch (e) {
            console.warn(`Could not load cached analysis for ${img.name}:`, e);
          }
        }
      }
      if (loaded.length > 0) {
        setAnalysisResults(loaded);
        setActiveResultIdx(0);
      }
    } catch (err) {
      console.warn("Pre-analyzed job loader error:", err);
    }
  };

  const loadSavedRun = async (runId: string) => {
    setIsProcessing(true);
    setErrorMsg(null);
    try {
      const data = await apiService.getAnalysis(runId);
      setAnalysisResults([{
        image_id: 'direct_run',
        image_name: data.projectName || 'Single Analysis',
        job_id: runId,
        analysis: data
      }]);
      setActiveResultIdx(0);
    } catch (err: any) {
      setErrorMsg(err.message || 'Failed to load analysis.');
    } finally {
      setIsProcessing(false);
    }
  };

  const handleToggleImage = (id: string) => {
    setSelectedImageIds(prev => {
      const next = new Set(prev);
      if (next.has(id)) {
        next.delete(id);
      } else {
        next.add(id);
      }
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

  const handleUploadImagesToProject = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files || e.target.files.length === 0) return;
    const files = Array.from(e.target.files);
    e.target.value = '';
    setIsUploadingImages(true);
    setErrorMsg(null);
    try {
      const uploaded = await addImagesToActiveProject(files);
      await refreshActiveProject();
      // Add newly uploaded to selection
      setSelectedImageIds(prev => {
        const next = new Set(prev);
        uploaded.forEach(u => next.add(u.id));
        return next;
      });
    } catch (err: any) {
      setErrorMsg(err.message || 'Failed to upload images to project.');
    } finally {
      setIsUploadingImages(false);
    }
  };

  const handleDeleteImage = async (e: React.MouseEvent, imageId: string) => {
    e.stopPropagation();
    setDeletingImageId(imageId);
    setErrorMsg(null);
    try {
      await deleteImageFromActiveProject(imageId);
      setSelectedImageIds((prev) => {
        const next = new Set(prev);
        next.delete(imageId);
        return next;
      });
      setAnalysisResults((prev) => {
        const next = prev.filter((item) => item.image_id !== imageId);
        setActiveResultIdx((idx) => (idx >= next.length ? Math.max(0, next.length - 1) : idx));
        return next;
      });
    } catch (err: any) {
      setErrorMsg(err.message || 'Failed to delete image from project.');
    } finally {
      setDeletingImageId(null);
    }
  };

  const hasAnalyzedImages =
    analysisResults.length > 0 ||
    Boolean(activeProject?.images?.some((img) => img.has_analysis && img.analysis_job_id));

  const currentResult: AnalysisResult | null =
    analysisResults.length > 0 && activeResultIdx < analysisResults.length
      ? analysisResults[activeResultIdx].analysis
      : null;

  const triggerAnalysis = async () => {
    if (!activeProject || activeProject.images.length === 0) {
      setErrorMsg("Active project has no images. Please add satellite imagery first.");
      return;
    }
    if (selectedImageIds.size === 0) {
      setErrorMsg("Please select at least 1 image to analyze.");
      return;
    }

    setIsProcessing(true);
    setErrorMsg(null);
    setAnalysisResults([]);
    setSelectedIssue(null);
    setProgressStages(INITIAL_STAGES.map(s => ({ ...s, status: 'idle' })));

    // Drive the indicator from backend stage markers, not a client-side timer.
    const progressInterval = setInterval(async () => {
      try {
        const progress = await apiService.getProjectAnalysisProgress(activeProject.id);
        const stage = progress.stage || 'input';
        if (stage === 'failed') {
          setProgressStages((stages) => stages.map((s) => ({ ...s, status: 'failed' })));
          return;
        }
        if (stage === 'complete') {
          setProgressStages((stages) => stages.map((s) => ({ ...s, status: 'completed' })));
          return;
        }
        const currentIndex = INITIAL_STAGES.findIndex((s) => s.id === stage);
        if (currentIndex >= 0) {
          setProgressStages((stages) => stages.map((s, idx) => ({
            ...s,
            status: idx < currentIndex ? 'completed' :
              idx === currentIndex ? 'processing' : 'idle',
          })));
        }
      } catch {
        // The analysis request remains authoritative if progress polling fails.
      }
    }, 500);

    try {
      const response = await apiService.analyzeProjectImages(
        activeProject.id,
        Array.from(selectedImageIds),
        config
      );

      clearInterval(progressInterval);
      setProgressStages((stages) => stages.map((s) => ({ ...s, status: 'completed' })));

      if (response.results && response.results.length > 0) {
        setAnalysisResults(response.results);
        setActiveResultIdx(0);
        await refreshActiveProject();
      } else {
        setErrorMsg("Analysis completed but no road networks were generated.");
      }
    } catch (err: any) {
      clearInterval(progressInterval);
      setProgressStages((stages) => stages.map((s) => ({ ...s, status: 'failed' })));
      setErrorMsg(err.message || 'Road extraction pipeline failed.');
    } finally {
      clearInterval(progressInterval);
      setIsProcessing(false);
    }
  };

  const handleGenerateReport = async () => {
    if (!currentResult) return;
    setIsGeneratingReport(true);
    setReportError(null);
    try {
      const res = await apiService.generateReport(currentResult.projectId);
      const link = document.createElement('a');
      link.href = res.reportUrl;
      link.setAttribute('download', `${currentResult.projectName.replace(/\s+/g, '_')}_report.pdf`);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    } catch (err: any) {
      console.error("PDF generation failed:", err);
      setReportError(err.message || "Failed to generate report.");
    } finally {
      setIsGeneratingReport(false);
    }
  };

  return (
    <div className="flex h-screen overflow-hidden bg-[#070a0e] text-[#c9d1d9] font-sans">
      <input
        type="file"
        ref={fileInputRef}
        onChange={handleUploadImagesToProject}
        multiple
        accept="image/*,.tif,.tiff"
        className="hidden"
      />

      {/* LEFT PANEL: Project Images & Batch Extraction Setup */}
      <div className="w-84 border-r border-[#1f242c] bg-[#0b0f14] flex flex-col justify-between p-5 shrink-0 overflow-y-auto z-10 space-y-4">
        <div className="space-y-4">
          <div className="flex items-center justify-between gap-2 mb-2">
            <button
              onClick={() => navigate('/overview')}
              className="flex items-center gap-1.5 text-gray-400 hover:text-white text-xs font-semibold font-mono transition-colors cursor-pointer"
            >
              ← BACK TO HOME
            </button>
            <ModuleSwitcher forceUnlocked={hasAnalyzedImages} />
          </div>

          {/* Project Header & Quick Switcher */}
          <div className="space-y-1 relative">
            <span className="text-[10px] font-bold tracking-widest text-emerald-400 font-mono uppercase">
              1. PROJECT CONTEXT
            </span>
            <button
              type="button"
              onClick={() => setIsProjectMenuOpen((v) => !v)}
              className="w-full p-3 bg-gray-900/60 hover:bg-gray-900 border border-[#1f242c] hover:border-emerald-500/40 rounded-lg text-left flex items-center justify-between gap-2 transition-colors cursor-pointer"
            >
              <div className="min-w-0">
                <div className="text-xs font-bold text-white truncate">{activeProject?.name || 'No Active Project'}</div>
                <div className="text-[10px] text-gray-400 mt-0.5 truncate">{activeProject?.studyArea || 'Regional Area'}</div>
              </div>
              <ChevronDown className={`h-3.5 w-3.5 text-gray-400 shrink-0 transition-transform ${isProjectMenuOpen ? 'rotate-180' : ''}`} />
            </button>

            {isProjectMenuOpen && (
              <div
                className="absolute left-0 right-0 top-full mt-1 bg-[#0d1218] border border-[#1f242c] rounded-lg shadow-2xl z-30 py-1.5 max-h-52 overflow-y-auto"
                onMouseLeave={() => setIsProjectMenuOpen(false)}
              >
                {projects.map((p) => {
                  const isCurrent = p.id === activeProject?.id;
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => {
                        selectProject(p.id);
                        setIsProjectMenuOpen(false);
                      }}
                      className={`w-full flex items-center justify-between px-3 py-2 text-xs text-left transition-colors cursor-pointer ${
                        isCurrent ? 'bg-emerald-500/15 text-emerald-300 font-semibold' : 'text-gray-300 hover:bg-gray-800/70 hover:text-white'
                      }`}
                    >
                      <span className="truncate pr-2">{p.name}</span>
                      {isCurrent && <Check className="h-3.5 w-3.5 text-emerald-400 shrink-0" />}
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Image Selection Checklist */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-bold tracking-widest text-gray-400 font-mono uppercase">
                2. SELECT IMAGES TO ANALYZE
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

            {/* Images List */}
            {activeProject && activeProject.images.length > 0 ? (
              <div className="space-y-1.5 max-h-52 overflow-y-auto pr-1">
                {activeProject.images.map((img) => {
                  const isChecked = selectedImageIds.has(img.id);
                  const isDeleting = deletingImageId === img.id;
                  return (
                    <div
                      key={img.id}
                      onClick={() => handleToggleImage(img.id)}
                      className={`flex items-center justify-between p-2.5 rounded border transition-all cursor-pointer group ${isChecked
                        ? 'bg-emerald-500/10 border-emerald-500/40 text-white'
                        : 'bg-gray-900/40 border-[#1f242c] text-gray-400 hover:border-gray-700'
                        } ${isDeleting ? 'opacity-50' : ''}`}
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

                      <div className="flex items-center gap-1.5 shrink-0" onClick={(e) => e.stopPropagation()}>
                        {img.has_analysis && (
                          <span className="text-[9px] bg-emerald-500/20 text-emerald-400 px-1.5 py-0.5 rounded font-mono shrink-0">
                            Ready
                          </span>
                        )}
                        <button
                          type="button"
                          disabled={isDeleting}
                          title={`Delete "${img.name}"`}
                          aria-label={`Delete image ${img.name}`}
                          onClick={(e) => handleDeleteImage(e, img.id)}
                          className="p-1 rounded text-gray-500 hover:text-red-400 hover:bg-red-500/10 transition-colors cursor-pointer disabled:opacity-50"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="p-4 rounded border border-dashed border-[#1f242c] bg-gray-900/20 text-center space-y-2">
                <ImageIcon className="h-6 w-6 text-gray-600 mx-auto" />
                <p className="text-xs text-gray-400">No images in this project yet.</p>
              </div>
            )}

            {/* Add More Images Button */}
            <button
              type="button"
              disabled={isUploadingImages}
              onClick={() => fileInputRef.current?.click()}
              className="w-full flex items-center justify-center gap-1.5 py-2 px-3 rounded border border-dashed border-[#1f242c] hover:border-emerald-500/50 bg-gray-900/30 hover:bg-emerald-500/5 text-gray-300 hover:text-emerald-400 text-xs font-semibold transition-all cursor-pointer disabled:opacity-50 disabled:cursor-wait"
            >
              <Plus className="h-3.5 w-3.5" />
              <span>{isUploadingImages ? 'Uploading Images...' : 'Add Images to Project'}</span>
            </button>
          </div>
        </div>

        {/* Action Button */}
        <div className="pt-4 border-t border-[#1f242c]">
          <button
            onClick={triggerAnalysis}
            disabled={isProcessing || selectedImageIds.size === 0}
            className="w-full flex items-center justify-center gap-2 py-3 bg-emerald-500 hover:bg-emerald-600 disabled:bg-gray-800 disabled:text-gray-500 disabled:cursor-not-allowed text-[#070a0e] font-bold rounded text-xs tracking-wider uppercase transition-all shadow-md shadow-emerald-500/5 cursor-pointer"
          >
            <Play className="h-4 w-4 fill-current" />
            {isProcessing
              ? 'Analyzing Images...'
              : selectedImageIds.size === 0
                ? 'Select Images to Analyze'
                : `Analyze Selected Images (${selectedImageIds.size})`}
          </button>
        </div>
      </div>

      {/* CENTER PANEL: Full-Fidelity Interactive Visualization Canvas */}
      <div className="flex-1 flex flex-col bg-[#070a0e] overflow-hidden relative">
        {/* Top Multi-Image Result Selector Tabs */}
        {analysisResults.length > 0 && (
          <div className="h-12 border-b border-[#1f242c] bg-[#0b0f14] flex items-center px-4 gap-2 overflow-x-auto shrink-0 z-10">
            <span className="text-[10px] font-bold text-gray-500 uppercase tracking-widest font-mono mr-2 shrink-0">
              Analyzed Scenes:
            </span>
            {analysisResults.map((item, idx) => {
              const isActive = idx === activeResultIdx;
              return (
                <button
                  key={item.job_id}
                  onClick={() => setActiveResultIdx(idx)}
                  className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all cursor-pointer shrink-0 ${isActive
                    ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/50 shadow-sm'
                    : 'bg-gray-900/60 text-gray-400 hover:bg-gray-800 hover:text-white border border-[#1f242c]'
                    }`}
                >
                  <ImageIcon className={`h-3.5 w-3.5 ${isActive ? 'text-emerald-400' : 'text-gray-500'}`} />
                  <span className="truncate max-w-[140px]">{item.image_name}</span>
                  <span className="text-[9px] font-mono text-gray-400 bg-black/40 px-1 py-0.2 rounded">
                    #{item.job_id.slice(-6)}
                  </span>
                </button>
              );
            })}
          </div>
        )}

        {/* Center Viewer */}
        <div className="flex-1 relative flex flex-col">
          {errorMsg && (
            <div className="m-4 p-3 bg-red-500/10 border border-red-500/30 text-red-400 text-xs rounded flex items-center justify-between z-20">
              <div className="flex items-center gap-2">
                <AlertTriangle className="h-4 w-4 shrink-0" />
                <span>{errorMsg}</span>
              </div>
              <button onClick={() => setErrorMsg(null)} className="text-red-400 hover:text-red-300 font-bold">×</button>
            </div>
          )}

          {currentResult ? (
            <ImageViewer
              result={currentResult}
              selectedIssue={selectedIssue}
              onSelectIssue={setSelectedIssue}
            />
          ) : (
            <div className="flex-1 flex flex-col items-center justify-center text-center p-8">
              <div className="bg-gray-900/50 border border-[#1f242c] p-6 rounded-full mb-4">
                <Layers className="h-10 w-10 text-gray-600" />
              </div>
              <h3 className="text-sm font-semibold text-white mb-1">
                {activeProject && activeProject.images.length > 0
                  ? 'Ready for Road Extraction'
                  : 'No Imagery in Current Project'}
              </h3>
              <p className="text-xs text-gray-500 max-w-sm">
                {activeProject && activeProject.images.length > 0
                  ? 'Select one or more images on the left panel and click "Analyze Selected Images" to execute the AI pipeline.'
                  : 'Click "+ Add Images" in the top bar or left panel to upload satellite imagery.'}
              </p>
            </div>
          )}
        </div>

        {/* Bottom Pipeline Progress Bar (when processing) */}
        {isProcessing && (
          <div className="border-t border-[#1f242c] bg-[#0b0f14] p-3 shrink-0">
            <div className="flex items-center justify-between gap-1 overflow-x-auto">
              {progressStages.map((stage) => (
                <div key={stage.id} className="flex items-center gap-1.5 shrink-0 px-2 py-1 rounded bg-gray-900/50">
                  <span className={`h-2 w-2 rounded-full ${stage.status === 'completed' ? 'bg-emerald-400' :
                    stage.status === 'processing' ? 'bg-amber-400 animate-pulse' :
                      stage.status === 'failed' ? 'bg-red-400' : 'bg-gray-700'
                    }`} />
                  <span className="text-[10px] font-mono text-gray-300">{stage.name}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* RIGHT PANEL: Individual Real Telemetry & GIS Downloads */}
      <div className="w-80 border-l border-[#1f242c] bg-[#0b0f14] flex flex-col justify-between p-5 shrink-0 overflow-y-auto z-10 space-y-4">
        {currentResult ? (
          <div className="space-y-4">
            {/* Header */}
            <div>
              <span className="text-[10px] font-bold tracking-widest text-emerald-400 font-mono uppercase">
                SCENE TELEMETRY
              </span>
              <h2 className="text-sm font-bold text-white mt-1 truncate">{currentResult.projectName}</h2>
              <div className="text-[10px] text-gray-400 font-mono mt-0.5">
                Job ID: {currentResult.projectId} • {currentResult.resolution}
              </div>
            </div>

            {/* Key Metrics Cards */}
            <div className="grid grid-cols-2 gap-2">
              <div className="p-3 bg-gray-900/60 border border-[#1f242c] rounded-lg">
                <span className="text-[10px] text-gray-400 uppercase tracking-wider block">Road Length</span>
                <span className="text-lg font-bold text-white font-mono">
                  {currentResult.networkSummary.totalRoadLength?.value || 0}
                  <span className="text-xs font-normal text-emerald-400 ml-1">
                    {currentResult.networkSummary.totalRoadLength?.unit || 'px'}
                  </span>
                </span>
              </div>

              <div className="p-3 bg-gray-900/60 border border-[#1f242c] rounded-lg">
                <span className="text-[10px] text-gray-400 uppercase tracking-wider block">Connectivity</span>
                <span className="text-lg font-bold text-emerald-400 font-mono">
                  {currentResult.networkSummary.connectivity || '100%'}
                </span>
              </div>

              <div className="p-3 bg-gray-900/60 border border-[#1f242c] rounded-lg">
                <span className="text-[10px] text-gray-400 uppercase tracking-wider block">Segments</span>
                <span className="text-lg font-bold text-white font-mono">
                  {currentResult.networkSummary.roadSegments?.value || 0}
                </span>
              </div>

              <div className="p-3 bg-gray-900/60 border border-[#1f242c] rounded-lg">
                <span className="text-[10px] text-gray-400 uppercase tracking-wider block">Intersections</span>
                <span className="text-lg font-bold text-cyan-400 font-mono">
                  {currentResult.topology?.intersections || 0}
                </span>
              </div>
            </div>

            {/* Graph Topology Breakdown */}
            <div className="p-3 bg-gray-900/40 border border-[#1f242c] rounded-lg space-y-2 text-xs">
              <span className="text-[10px] font-bold text-gray-400 uppercase tracking-wider block font-mono">
                Topology Diagnostics
              </span>
              <div className="flex justify-between text-gray-300">
                <span>Dead Ends:</span>
                <span className="text-amber-400 font-bold font-mono">{currentResult.topology?.deadEnds || 0}</span>
              </div>
              <div className="flex justify-between text-gray-300">
                <span>Components:</span>
                <span className="text-white font-bold font-mono">{currentResult.topology?.connectedComponents || 1}</span>
              </div>
              <div className="flex justify-between text-gray-300">
                <span>Disconnected Segments:</span>
                <span className="text-white font-bold font-mono">{currentResult.topology?.disconnectedSegments || 0}</span>
              </div>
            </div>


          </div>
        ) : (
          <div className="flex-1 flex flex-col items-center justify-center text-center p-4 text-gray-500 text-xs">
            <Info className="h-6 w-6 mb-2 text-gray-600" />
            <p>No telemetry available.</p>
            <p className="text-[10px] text-gray-600 mt-1">Select an analyzed image to inspect metrics.</p>
          </div>
        )}

        {/* GIS & Report Export Actions */}
        {currentResult && (
          <div className="pt-4 border-t border-[#1f242c] space-y-2">
            <a
              href={apiService.getLayerUrl(currentResult.projectId, 'geojson')}
              download="road_network.geojson"
              className="w-full flex items-center justify-center gap-1.5 py-2 px-3 rounded bg-gray-900 hover:bg-gray-800 text-emerald-400 text-xs font-bold transition-colors cursor-pointer border border-[#1f242c]"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Export GeoJSON</span>
            </a>

            <button
              onClick={handleGenerateReport}
              disabled={isGeneratingReport}
              className="w-full flex items-center justify-center gap-1.5 py-2 px-3 rounded bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-400 text-xs font-bold transition-colors cursor-pointer border border-emerald-500/30"
            >
              <Download className="h-3.5 w-3.5" />
              <span>{isGeneratingReport ? 'Generating PDF...' : 'Download Executive Report (PDF)'}</span>
            </button>
            {reportError && (
              <p className="text-[10px] text-red-400 font-mono leading-snug">{reportError}</p>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
