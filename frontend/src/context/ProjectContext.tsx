import React, { createContext, useContext, useState, useEffect, useCallback, ReactNode } from 'react';
import { Project, ProjectImage } from '../types';
import { apiService } from '../services/api';

interface ProjectContextType {
  projects: Project[];
  activeProject: Project | null;
  activeProjectId: string | null;
  isLoading: boolean;
  error: string | null;
  selectProject: (projectId: string) => void;
  createProject: (name: string, studyArea: string, description?: string) => Promise<Project>;
  deleteProject: (projectId: string) => Promise<void>;
  addImagesToActiveProject: (files: File[]) => Promise<ProjectImage[]>;
  deleteImageFromActiveProject: (imageId: string) => Promise<void>;
  refreshProjects: () => Promise<void>;
  refreshActiveProject: () => Promise<void>;
}

const ProjectContext = createContext<ProjectContextType | undefined>(undefined);

const ACTIVE_PROJECT_KEY = 'geoai_active_project_id';

export const ProjectProvider: React.FC<{ children: ReactNode }> = ({ children }) => {
  const [projects, setProjects] = useState<Project[]>([]);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(() => {
    return localStorage.getItem(ACTIVE_PROJECT_KEY) || null;
  });
  const [activeProject, setActiveProject] = useState<Project | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const fetchProjects = useCallback(async () => {
    setIsLoading(true);
    setError(null);
    try {
      let list = await apiService.getProjects();
      if (list.length === 0) {
        // Create an initial default project if workspace is fresh
        const initial = await apiService.createProject('Regional Road Network Analysis', 'Regional Study Area', 'Default regional analysis project');
        list = [initial];
      }
      setProjects(list);

      // Determine active project
      const savedId = localStorage.getItem(ACTIVE_PROJECT_KEY);
      const match = list.find((p) => p.id === savedId) || list[0];
      if (match) {
        setActiveProjectId(match.id);
        setActiveProject(match);
        localStorage.setItem(ACTIVE_PROJECT_KEY, match.id);
      }
    } catch (err: any) {
      console.error('Failed to load projects:', err);
      setError(err.message || 'Failed to load projects');
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchProjects();
  }, [fetchProjects]);

  const selectProject = useCallback(
    (projectId: string) => {
      const match = projects.find((p) => p.id === projectId);
      if (match) {
        setActiveProjectId(match.id);
        setActiveProject(match);
        localStorage.setItem(ACTIVE_PROJECT_KEY, match.id);
      }
    },
    [projects]
  );

  const refreshActiveProject = useCallback(async () => {
    if (!activeProjectId) return;
    try {
      const updated = await apiService.getProject(activeProjectId);
      setActiveProject(updated);
      setProjects((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));
    } catch (err: any) {
      console.warn('Could not refresh active project:', err);
    }
  }, [activeProjectId]);

  const createProject = useCallback(
    async (name: string, studyArea: string, description: string = ''): Promise<Project> => {
      const created = await apiService.createProject(name, studyArea, description);
      setProjects((prev) => [created, ...prev]);
      setActiveProjectId(created.id);
      setActiveProject(created);
      localStorage.setItem(ACTIVE_PROJECT_KEY, created.id);
      return created;
    },
    []
  );

  const deleteProject = useCallback(
    async (projectId: string) => {
      await apiService.deleteProject(projectId);
      const remaining = projects.filter((p) => p.id !== projectId);
      setProjects(remaining);
      if (activeProjectId === projectId) {
        const nextActive = remaining[0] || null;
        setActiveProjectId(nextActive ? nextActive.id : null);
        setActiveProject(nextActive);
        if (nextActive) {
          localStorage.setItem(ACTIVE_PROJECT_KEY, nextActive.id);
        } else {
          localStorage.removeItem(ACTIVE_PROJECT_KEY);
        }
      }
    },
    [projects, activeProjectId]
  );

  const addImagesToActiveProject = useCallback(
    async (files: File[]): Promise<ProjectImage[]> => {
      if (!activeProjectId) {
        throw new Error('No active project selected.');
      }
      const res = await apiService.uploadProjectImages(activeProjectId, files);
      setActiveProject(res.project);
      setProjects((prev) => prev.map((p) => (p.id === res.project.id ? res.project : p)));
      return res.uploaded;
    },
    [activeProjectId]
  );

  const deleteImageFromActiveProject = useCallback(
    async (imageId: string) => {
      if (!activeProjectId) return;
      const res = await apiService.deleteProjectImage(activeProjectId, imageId);
      setActiveProject(res.project);
      setProjects((prev) => prev.map((p) => (p.id === res.project.id ? res.project : p)));
    },
    [activeProjectId]
  );

  return (
    <ProjectContext.Provider
      value={{
        projects,
        activeProject,
        activeProjectId,
        isLoading,
        error,
        selectProject,
        createProject,
        deleteProject,
        addImagesToActiveProject,
        deleteImageFromActiveProject,
        refreshProjects: fetchProjects,
        refreshActiveProject,
      }}
    >
      {children}
    </ProjectContext.Provider>
  );
};

export const useProject = (): ProjectContextType => {
  const context = useContext(ProjectContext);
  if (!context) {
    throw new Error('useProject must be used within a ProjectProvider');
  }
  return context;
};
