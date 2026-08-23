import { BrowserRouter, Routes, Route } from 'react-router-dom';
import { ProjectProvider } from './context/ProjectContext';
import AppShell from './components/AppShell';
import LandingOverview from './pages/LandingOverview';
import AnalysisWorkspace from './pages/AnalysisWorkspace';
import NewRouteDiscovery from './pages/NewRouteDiscovery';
import RoadClassification from './pages/RoadClassification';
import NetworkIntelligence from './pages/NetworkIntelligence';
import ComparisonMode from './pages/ComparisonMode';

function App() {
  return (
    <BrowserRouter>
      <ProjectProvider>
        <AppShell>
          <Routes>
            <Route path="/" element={<LandingOverview />} />
            <Route path="/workspace" element={<AnalysisWorkspace />} />
            <Route path="/discovery" element={<NewRouteDiscovery />} />
            <Route path="/classification" element={<RoadClassification />} />
            <Route path="/intelligence" element={<NetworkIntelligence />} />
            <Route path="/comparison" element={<ComparisonMode />} />
          </Routes>
        </AppShell>
      </ProjectProvider>
    </BrowserRouter>
  );
}

export default App;

