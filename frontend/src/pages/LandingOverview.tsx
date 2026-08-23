import React, { useState, useRef } from 'react';
import { Link } from 'react-router-dom';
import { 
  ArrowRight, 
  MapPin, 
  Clock, 
  Cpu, 
  GitBranch, 
  Hash, 
  Database,
  Calendar,
  FolderOpen,
  Plus,
  Image as ImageIcon,
  Compass,
  Tag,
  Layers,
  UploadCloud,
  CheckCircle2,
  Trash2
} from 'lucide-react';
import { useProject } from '../context/ProjectContext';

export default function LandingOverview() {
  const { 
    projects, 
    activeProject, 
    selectProject, 
    createProject, 
    deleteProject, 
    addImagesToActiveProject,
    deleteImageFromActiveProject,
    refreshActiveProject 
  } = useProject();

  const [isUploading, setIsUploading] = useState(false);
  const [isCreateModalOpen, setIsCreateModalOpen] = useState(false);
  const [projName, setProjName] = useState('');
  const [projArea, setProjArea] = useState('');
  const [projDesc, setProjDesc] = useState('');

  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleCreateSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!projName.trim()) return;
    try {
      await createProject(projName.trim(), projArea.trim() || 'Regional Area', projDesc.trim());
      setIsCreateModalOpen(false);
      setProjName('');
      setProjArea('');
      setProjDesc('');
    } catch (err: any) {
      alert(err.message || 'Failed to create project');
    }
  };

  const handleFilesSelected = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files || e.target.files.length === 0) return;
    const files = Array.from(e.target.files);
    setIsUploading(true);
    try {
      await addImagesToActiveProject(files);
      await refreshActiveProject();
    } catch (err: any) {
      alert(err.message || 'Failed to upload images.');
    } finally {
      setIsUploading(false);
    }
  };

  return (
    <div className="h-full overflow-y-auto p-8 space-y-8 bg-[#070a0e]">
      <input 
        type="file" 
        ref={fileInputRef} 
        onChange={handleFilesSelected} 
        multiple 
        accept="image/*,.tif,.tiff" 
        className="hidden" 
      />

      {/* Active Project Hero Banner */}
      <div className="bg-gradient-to-r from-emerald-950/40 via-gray-900/60 to-blue-950/30 border border-[#1f242c] p-8 rounded-xl relative overflow-hidden">
        <div className="max-w-4xl space-y-4 relative z-10">
          <div className="flex items-center gap-2">
            <span className="px-2.5 py-1 rounded-full text-[10px] font-mono font-bold tracking-wider text-emerald-400 bg-emerald-500/10 border border-emerald-500/20 uppercase">
              Project Hub
            </span>
            <span className="text-xs text-gray-400 font-mono">
              ID: {activeProject?.id || 'none'}
            </span>
          </div>

          <div>
            <h1 className="text-2xl font-bold text-white tracking-tight">
              {activeProject?.name || 'Regional Road Network Project'}
            </h1>
            <p className="text-sm text-gray-400 mt-1">
              Study Region: <span className="text-emerald-400 font-semibold">{activeProject?.studyArea || 'Regional Area'}</span>
              {activeProject?.description ? ` • ${activeProject.description}` : ''}
            </p>
          </div>
        </div>
      </div>

      {/* Project Images Gallery */}
      <div className="border border-[#1f242c] bg-[#0b0f14]/80 rounded-xl p-6 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-bold text-white uppercase tracking-wider font-mono flex items-center gap-2">
              <ImageIcon className="h-4 w-4 text-emerald-400" />
              Project Imagery Library ({activeProject?.images.length || 0})
            </h2>
            <p className="text-xs text-gray-400 mt-0.5">
              These images are stored locally and accessible across all feature modules.
            </p>
          </div>

          <button
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-1.5 px-3 py-1.5 bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-400 border border-emerald-500/30 rounded text-xs font-semibold cursor-pointer transition-colors"
          >
            <Plus className="h-3.5 w-3.5" />
            <span>Upload Image</span>
          </button>
        </div>

        {activeProject && activeProject.images.length > 0 ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
            {activeProject.images.map((img) => (
              <div 
                key={img.id}
                className="bg-gray-900/60 border border-[#1f242c] hover:border-emerald-500/40 rounded-lg overflow-hidden group transition-all"
              >
                <div className="h-40 bg-black/60 relative overflow-hidden flex items-center justify-center">
                  <img 
                    src={img.url} 
                    alt={img.name} 
                    className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                    onError={(e) => {
                      (e.target as HTMLElement).style.display = 'none';
                    }}
                  />
                  <div className="absolute top-2 right-2 flex gap-1">
                    {img.has_analysis ? (
                      <span className="px-2 py-0.5 rounded bg-emerald-500/90 text-[#070a0e] text-[9px] font-bold font-mono">
                        Analyzed
                      </span>
                    ) : (
                      <span className="px-2 py-0.5 rounded bg-gray-800/90 text-gray-300 text-[9px] font-mono border border-gray-700">
                        Raw
                      </span>
                    )}
                  </div>
                </div>

                <div className="p-3.5 space-y-2">
                  <div className="flex items-start justify-between">
                    <div className="truncate pr-2">
                      <h4 className="text-xs font-bold text-white truncate" title={img.name}>{img.name}</h4>
                      <p className="text-[10px] text-gray-500 font-mono mt-0.5">{img.width}×{img.height} • {img.fileSize}</p>
                    </div>
                    <button
                      onClick={() => deleteImageFromActiveProject(img.id)}
                      className="text-gray-600 hover:text-red-400 p-1 transition-colors"
                      title="Delete Image"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>

                  <div className="pt-2 border-t border-gray-800/60 flex gap-2">
                    <Link
                      to="/workspace"
                      className="flex-1 text-center py-1.5 rounded bg-gray-800 hover:bg-emerald-500/20 text-gray-300 hover:text-emerald-300 text-[10px] font-semibold transition-colors"
                    >
                      Analyze →
                    </Link>
                    <Link
                      to="/discovery"
                      className="flex-1 text-center py-1.5 rounded bg-gray-800 hover:bg-cyan-500/20 text-gray-300 hover:text-cyan-300 text-[10px] font-semibold transition-colors"
                    >
                      Route →
                    </Link>
                  </div>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div 
            onClick={() => fileInputRef.current?.click()}
            className="border-2 border-dashed border-[#1f242c] hover:border-emerald-500/40 rounded-xl p-12 text-center cursor-pointer transition-all bg-gray-900/20 group space-y-3"
          >
            <div className="h-12 w-12 rounded-full bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center mx-auto group-hover:scale-110 transition-transform">
              <UploadCloud className="h-6 w-6 text-emerald-400" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white">No images in this project yet</h3>
              <p className="text-xs text-gray-500 mt-1">Click to select and upload satellite imagery (JPG, PNG, TIFF).</p>
            </div>
          </div>
        )}
      </div>

      {/* Projects Directory & Management */}
      <div className="border border-[#1f242c] bg-[#0b0f14]/80 rounded-xl p-6 space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-bold text-white uppercase tracking-wider font-mono flex items-center gap-2">
              <FolderOpen className="h-4 w-4 text-emerald-400" />
              Saved Local Projects ({projects.length})
            </h2>
            <p className="text-xs text-gray-400 mt-0.5">
              Switch between local projects or create new project directories.
            </p>
          </div>

          <button
            onClick={() => setIsCreateModalOpen(true)}
            className="flex items-center gap-1.5 px-3 py-1.5 bg-emerald-500 hover:bg-emerald-600 text-[#070a0e] rounded text-xs font-bold cursor-pointer transition-colors shadow-sm"
          >
            <Plus className="h-3.5 w-3.5" />
            <span>Create Project</span>
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {projects.map((proj) => {
            const isActive = proj.id === activeProject?.id;
            return (
              <div 
                key={proj.id}
                className={`p-4 rounded-lg border transition-all ${
                  isActive 
                    ? 'bg-emerald-500/10 border-emerald-500/50 shadow-md shadow-emerald-500/5' 
                    : 'bg-gray-900/40 border-[#1f242c] hover:border-gray-700'
                }`}
              >
                <div className="flex items-start justify-between">
                  <div>
                    <h3 className="text-sm font-bold text-white truncate max-w-[200px]">{proj.name}</h3>
                    <p className="text-xs text-gray-400 mt-0.5">{proj.studyArea}</p>
                  </div>
                  {isActive ? (
                    <span className="px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-400 text-[10px] font-bold font-mono">
                      Active
                    </span>
                  ) : (
                    <button
                      onClick={() => deleteProject(proj.id)}
                      className="text-gray-600 hover:text-red-400 p-1"
                      title="Delete Project"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>

                <div className="mt-4 pt-3 border-t border-gray-800/60 flex items-center justify-between text-xs">
                  <span className="text-gray-500 font-mono text-[10px]">{proj.images?.length || 0} images</span>
                  {!isActive && (
                    <button
                      onClick={() => selectProject(proj.id)}
                      className="text-emerald-400 hover:text-emerald-300 font-semibold cursor-pointer text-xs"
                    >
                      Switch to Project →
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* CREATE PROJECT MODAL */}
      {isCreateModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-sm p-4">
          <div className="bg-[#0b0f14] border border-[#1f242c] rounded-xl w-full max-w-md p-6 shadow-2xl space-y-4">
            <div className="flex items-center justify-between border-b border-[#1f242c] pb-3">
              <h3 className="font-bold text-white text-sm uppercase tracking-wide">Create New Project</h3>
              <button onClick={() => setIsCreateModalOpen(false)} className="text-gray-500 hover:text-white">✕</button>
            </div>
            <form onSubmit={handleCreateSubmit} className="space-y-3 text-xs">
              <div>
                <label className="block text-gray-400 font-bold uppercase tracking-wider text-[10px] mb-1">Project Name *</label>
                <input
                  type="text"
                  required
                  placeholder="e.g., Highland Corridor Study"
                  value={projName}
                  onChange={(e) => setProjName(e.target.value)}
                  className="w-full bg-gray-900 border border-[#1f242c] rounded px-3 py-2 text-white outline-none focus:border-emerald-500"
                />
              </div>
              <div>
                <label className="block text-gray-400 font-bold uppercase tracking-wider text-[10px] mb-1">Study Area</label>
                <input
                  type="text"
                  placeholder="e.g., Sector 4 North"
                  value={projArea}
                  onChange={(e) => setProjArea(e.target.value)}
                  className="w-full bg-gray-900 border border-[#1f242c] rounded px-3 py-2 text-white outline-none focus:border-emerald-500"
                />
              </div>
              <div>
                <label className="block text-gray-400 font-bold uppercase tracking-wider text-[10px] mb-1">Description</label>
                <textarea
                  rows={2}
                  placeholder="Optional description..."
                  value={projDesc}
                  onChange={(e) => setProjDesc(e.target.value)}
                  className="w-full bg-gray-900 border border-[#1f242c] rounded px-3 py-2 text-white outline-none focus:border-emerald-500"
                />
              </div>
              <div className="pt-2 flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setIsCreateModalOpen(false)}
                  className="px-4 py-2 rounded bg-gray-800 text-gray-300 font-bold text-xs"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={!projName.trim()}
                  className="px-4 py-2 rounded bg-emerald-500 text-[#070a0e] font-bold text-xs"
                >
                  Create Project
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
