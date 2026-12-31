// Password gate for the build guide on Vercel.
//
// The gate was added while the competition was running, when the guide had to stay
// private (rule 3.6, and guide Chapter 23). The repository is public now, so the
// same HTML can be read there; the gate stays until the owner decides to remove
// it. Vercel runs this before serving
// any page: no correct username and password, no page. The browser shows its own
// login box (HTTP Basic authentication), and the HTML is never sent until the
// check passes, so this is real protection, not a script hiding the page.
//
// The username and password live in the Vercel project's Environment Variables
// (GUIDE_USER, GUIDE_PASSWORD), never in git. If either is missing the site
// refuses everyone rather than opening up: it fails closed.

export const config = { matcher: "/:path*" };

export default function middleware(request) {
  const user = process.env.GUIDE_USER;
  const password = process.env.GUIDE_PASSWORD;
  if (!user || !password) {
    return new Response("Site not configured: set GUIDE_USER and GUIDE_PASSWORD.", {
      status: 503,
      headers: { "Cache-Control": "no-store" },
    });
  }

  const header = request.headers.get("authorization") || "";
  if (header.startsWith("Basic ")) {
    let decoded = "";
    try {
      decoded = atob(header.slice(6));
    } catch {
      decoded = "";
    }
    const split = decoded.indexOf(":"); // a password may itself contain ":"
    if (split >= 0 && decoded.slice(0, split) === user && decoded.slice(split + 1) === password) {
      return; // correct: carry on and serve the page
    }
  }

  return new Response("Login required.", {
    status: 401,
    headers: {
      "WWW-Authenticate": 'Basic realm="Knee build guide", charset="UTF-8"',
      "Cache-Control": "no-store",
    },
  });
}
