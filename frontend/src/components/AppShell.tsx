import React, { useState, useRef, useEffect } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { useTransition } from '../context/TransitionContext';
import { 
  Activity, 
  Map, 
  FolderOpen,
  GitMerge, 
  Layers, 
  Compass, 
  Tag, 
  Plus, 
  Check,
  ChevronDown
} from 'lucide-react';
import { useProject } from '../context/ProjectContext';

interface AppShellProps {
  children: React.ReactNode;
}

export default function AppShell({ children }: AppShellProps) {
  const location = useLocation();
  const navigate = useNavigate();
  const { 
    projects, 
    activeProject, 
    selectProject, 
    addImagesToActiveProject,
    refreshActiveProject 
  } = useProject();

  const { state: transitionState } = useTransition();
  const isSlidingActive = transitionState === 'sliding';

  const [isProjectDropdownOpen, setIsProjectDropdownOpen] = useState(false);
  const [isUploadingImages, setIsUploadingImages] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFilesSelected = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files || e.target.files.length === 0) return;
    const fileList = Array.from(e.target.files);
    setIsUploadingImages(true);
    try {
      await addImagesToActiveProject(fileList);
      await refreshActiveProject();
    } catch (err: any) {
      alert(err.message || 'Failed to upload images.');
    } finally {
      setIsUploadingImages(false);
    }
  };

  const menuItems = [
    { label: 'Analysis Workspace', path: '/analysis', icon: Map },
    { label: 'New Route Discovery', path: '/routes', icon: Compass },
    { label: 'Road Classification', path: '/classification', icon: Tag },
    { label: 'Network Intelligence', path: '/network', icon: GitMerge },
    { label: 'Comparison Mode', path: '/comparison', icon: Layers },
  ];

  return (
    <div className={`flex h-screen bg-[#070a0e] text-[#c9d1d9] font-sans overflow-hidden ${isSlidingActive ? 'transition-active' : ''}`}>
      {/* Hidden Global File Input for Adding Images */}
      <input 
        type="file" 
        ref={fileInputRef} 
        onChange={handleFilesSelected} 
        multiple 
        accept="image/*,.tif,.tiff" 
        className="hidden" 
      />

      {/* Sidebar Navigation */}
      <aside className="w-64 border-r border-[#1f242c] bg-[#0b0f14] flex flex-col justify-between shrink-0">
        <div>
          {/* Header */}
          <div className="h-16 border-b border-[#1f242c] flex items-center px-6 gap-3">
            <div className="bg-emerald-500/10 p-2 rounded border border-emerald-500/25">
              <Activity className="h-5 w-5 text-emerald-400" />
            </div>
            <div>
              <div className="font-bold text-white tracking-wider text-sm font-mono">ROADINTEL</div>
              <div className="text-[10px] text-gray-500 font-medium uppercase tracking-widest">GeoAI Engine</div>
            </div>
          </div>

          {/* Active Project Quick Switcher in Sidebar */}
          <div className="p-4 border-b border-[#1f242c] bg-gray-950/40 relative">
            <div 
              onClick={() => setIsProjectDropdownOpen(!isProjectDropdownOpen)}
              className="cursor-pointer group"
            >
              <div className="text-[10px] uppercase font-bold text-gray-400 flex items-center justify-between mb-1.5">
                <span className="flex items-center gap-1 group-hover:text-emerald-400 transition-colors">
                  <FolderOpen className="h-3 w-3 text-emerald-400" />
                  Active Project
                </span>
                <span className="text-emerald-400 font-mono text-[9px] bg-emerald-500/10 px-1.5 py-0.5 rounded border border-emerald-500/20">
                  {activeProject?.images.length || 0} Images
                </span>
              </div>
              <div className="flex items-center justify-between">
                <div className="truncate pr-2">
                  <div className="text-xs font-semibold text-white truncate group-hover:text-emerald-300 transition-colors" title={activeProject?.name || 'No Project'}>
                    {activeProject?.name || 'No Project Selected'}
                  </div>
                  <div className="text-[10px] text-gray-400 truncate mt-0.5">
                    {activeProject?.studyArea || 'Regional Area'}
                  </div>
                </div>
                <ChevronDown className="h-3.5 w-3.5 text-gray-500 group-hover:text-white transition-colors shrink-0" />
              </div>
            </div>

            {/* Dropdown Menu */}
            {isProjectDropdownOpen && (
              <div 
                className="absolute left-3 right-3 top-full mt-1 bg-[#0d1218] border border-[#1f242c] rounded-lg shadow-2xl z-50 py-2 space-y-1 backdrop-blur-md"
                onMouseLeave={() => setIsProjectDropdownOpen(false)}
              >
                <div className="px-3 py-1 text-[10px] font-bold text-gray-500 uppercase tracking-wider">
                  Select Project
                </div>
                <div className="max-h-56 overflow-y-auto space-y-0.5 px-1">
                  {projects.map((p) => {
                    const isSelected = p.id === activeProject?.id;
                    return (
                      <button
                        key={p.id}
                        onClick={() => {
                          selectProject(p.id);
                          setIsProjectDropdownOpen(false);
                        }}
                        className={`w-full flex items-center justify-between px-3 py-2 rounded text-left text-xs transition-colors cursor-pointer ${
                          isSelected 
                            ? 'bg-emerald-500/15 text-emerald-300 font-semibold' 
                            : 'text-gray-300 hover:bg-gray-800/60 hover:text-white'
                        }`}
                      >
                        <div className="truncate pr-2">
                          <div className="truncate">{p.name}</div>
                          <div className="text-[10px] text-gray-500 truncate">{p.studyArea}</div>
                        </div>
                        <div className="flex items-center gap-1 shrink-0 text-[10px] font-mono text-gray-400">
                          <span>{p.images?.length || 0} img</span>
                          {isSelected && <Check className="h-3.5 w-3.5 text-emerald-400" />}
                        </div>
                      </button>
                    );
                  })}
                </div>

                <div className="border-t border-[#1f242c] pt-2 px-2">
                  <button
                    onClick={() => {
                      setIsProjectDropdownOpen(false);
                      navigate('/project/new');
                    }}
                    className="w-full flex items-center justify-center gap-1.5 py-1.5 px-3 rounded bg-emerald-500/10 hover:bg-emerald-500/20 text-emerald-400 text-xs font-semibold transition-colors cursor-pointer border border-emerald-500/30"
                  >
                    <Plus className="h-3.5 w-3.5" />
                    <span>Create New Project</span>
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Nav Items */}
          <nav className="p-4 space-y-1">
            {menuItems.map((item) => {
              const active = location.pathname === item.path;
              const Icon = item.icon;
              return (
                <Link
                  key={item.path}
                  to={item.path}
                  className={`flex items-center gap-3 px-4 py-2.5 rounded text-sm transition-all duration-150 ${
                    active 
                      ? 'bg-emerald-500/10 border-l-2 border-emerald-500 text-white font-medium' 
                      : 'text-gray-400 hover:text-white hover:bg-gray-800/30'
                  }`}
                >
                  <Icon className={`h-4.5 w-4.5 ${active ? 'text-emerald-400' : 'text-gray-500'}`} />
                  {item.label}
                </Link>
              );
            })}
          </nav>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Header Bar */}
        <header className="h-16 border-b border-[#1f242c] bg-[#0b0f14] flex items-center justify-between px-8 z-20">
          <div className="flex items-center gap-4">
            <h1 className="text-sm font-semibold text-white tracking-wide font-mono uppercase">
              {menuItems.find((item) => item.path === location.pathname)?.label || 'Workspace'}
            </h1>
          </div>
        </header>

        {/* Content Viewport */}
        <main className="flex-1 overflow-hidden relative">
          {children}
        </main>
      </div>

    </div>
  );
}
