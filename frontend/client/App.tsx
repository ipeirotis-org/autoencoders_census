import "./global.css";

import { Toaster } from "@/components/ui/toaster";
import { createRoot } from "react-dom/client";
import { Toaster as Sonner } from "@/components/ui/sonner";
import { TooltipProvider } from "@/components/ui/tooltip";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import Index from "./pages/Index";
import JobProgress from "./pages/JobProgress";
import SamplePage from "./pages/SamplePage";
import AuthScreen from "./pages/AuthScreen";
import NotFound from "./pages/NotFound";
import { SiteLayout } from "@/components/layout/SiteLayout";
import { RootErrorBoundary } from "@/components/error-boundaries/RootErrorBoundary";

const queryClient = new QueryClient();

/**
 * Every page is open to anonymous visitors. Uploading, watching progress,
 * reading results and browsing the samples all work without an account;
 * the server ties an upload to the browser session that made it.
 *
 * /signin is optional and exists for one purpose: keeping analyses in an
 * account so they last beyond the guest retention window and follow the
 * user across browsers and devices.
 */
const App = () => (
  <RootErrorBoundary>
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <Toaster />
        <Sonner />
        <BrowserRouter>
          <SiteLayout>
            <Routes>
              <Route path="/" element={<Index />} />
              <Route path="/job/:id" element={<JobProgress />} />
              <Route path="/sample/:id" element={<SamplePage />} />
              <Route path="/signin" element={<AuthScreen />} />
              <Route path="*" element={<NotFound />} />
            </Routes>
          </SiteLayout>
        </BrowserRouter>
      </TooltipProvider>
    </QueryClientProvider>
  </RootErrorBoundary>
);

createRoot(document.getElementById("root")!).render(<App />);
