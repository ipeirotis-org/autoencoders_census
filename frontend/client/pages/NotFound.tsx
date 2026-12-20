import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";

const NotFound = () => (
  <div className="mx-auto max-w-3xl px-4 py-16 text-center">
    <h1 className="text-2xl font-bold text-slate-900">Page not found</h1>
    <p className="mt-2 text-sm text-slate-600">There is nothing at this address.</p>
    <Button asChild className="mt-5">
      <Link to="/">Go to the home page</Link>
    </Button>
  </div>
);

export default NotFound;
