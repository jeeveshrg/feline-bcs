import { UploadCard } from "@/components/UploadCard";

const GITHUB_URL = "https://github.com/jeeveshrg/feline-bcs";
const MODEL_CARD_URL = "https://github.com/jeeveshrg/feline-bcs/blob/main/model_card.md";

export default function Home() {
  return (
    <main>
      <div className="notice" role="note">
        <strong>Not veterinary advice.</strong> CatBCS is a non-diagnostic research tool and
        cannot replace a licensed veterinarian's hands-on examination.
      </div>

      <header className="site-header container">
        <a className="brand" href="/" aria-label="CatBCS home">
          Cat<span>BCS</span>
        </a>
        <nav aria-label="Primary navigation">
          <a href="#try">Try</a>
          <a href="#uncertainty">Uncertainty</a>
          <a href="#limitations">Limitations</a>
          <a href={GITHUB_URL}>GitHub</a>
        </nav>
      </header>

      <section className="hero">
        <div className="container hero-grid">
          <div className="hero-copy">
            <h1>CatBCS</h1>
            <p className="tagline">
              Estimate a cat's 9-point Body Condition Score from a single photo,
              with the FelineBCS research model handling inference on Hugging Face.
            </p>
            <p className="sub">
              The Vercel site is only the public frontend. The model runs in a
              separate Gradio Space and returns a score, weight group, classifier
              distribution, and reject flag.
            </p>
            <div className="hero-links">
              <a className="btn" href="#try">Upload image</a>
              <a className="btn ghost" href={MODEL_CARD_URL}>Model card</a>
            </div>
          </div>

          <div className="hero-media" aria-hidden="true">
            <img src="/catbcs-hero-cat.png" alt="" />
          </div>
        </div>
      </section>

      <section id="try" className="container section try-section">
        <div className="section-head">
          <h2>Try CatBCS</h2>
          <p className="muted">
            Upload a clear, side-on, full-body image. The prediction is a research
            estimate, not a clinical assessment.
          </p>
        </div>
        <UploadCard />
      </section>

      <section id="uncertainty" className="container section split-section">
        <div>
          <h2>Uncertainty and reject handling</h2>
          <p>
            FelineBCS compares a regressor with a 9-way classifier. If those heads
            disagree beyond the calibrated threshold, CatBCS flags the result as
            low-confidence instead of presenting false certainty.
          </p>
        </div>
        <div className="callout">
          <strong>Reject means unreliable.</strong>
          <p>
            Use a clearer photo or treat the estimate as out of scope. The reject
            flag is part of the model output, not a medical ruling.
          </p>
        </div>
      </section>

      <section id="limitations" className="container section">
        <div className="section-head">
          <h2>Model limitations</h2>
          <p className="muted">
            The project is intentionally cautious about where the model is useful.
          </p>
        </div>
        <ul className="limits">
          <li><strong>Weak labels.</strong> Scores come from model-generated labels, not veterinary ground truth.</li>
          <li><strong>Photo-only input.</strong> Real BCS includes palpation, which no image model can perform.</li>
          <li><strong>Imbalanced data.</strong> The source data is biased toward BCS 5 and weak at the tails.</li>
          <li><strong>Mixed species.</strong> FelineBCS was trained on cats and dogs, with known source contamination.</li>
          <li><strong>Image quality matters.</strong> Fluffy coats, occlusion, close-ups, and odd angles degrade reliability.</li>
        </ul>
      </section>

      <section className="container section">
        <div className="disclaimer">
          <h2>Non-veterinary disclaimer</h2>
          <p>
            CatBCS is a non-diagnostic research and triage aid. It is not
            veterinary advice, diagnosis, or a substitute for professional
            evaluation. Body condition and weight decisions for a real animal must
            be made by a licensed veterinarian with hands-on examination.
          </p>
        </div>
      </section>

      <footer className="container footer">
        <div>
          <strong>CatBCS</strong> is the public frontend for the FelineBCS research project.
        </div>
        <div className="footer-links">
          <a href={GITHUB_URL}>GitHub</a>
          <a href={MODEL_CARD_URL}>Model card</a>
        </div>
      </footer>
    </main>
  );
}
