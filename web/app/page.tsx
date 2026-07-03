import { UploadCard } from "@/components/UploadCard";

const GITHUB_URL = "https://github.com/jeeveshrg/feline-bcs";
const MODEL_CARD_URL = "https://github.com/jeeveshrg/feline-bcs/blob/main/model_card.md";

export default function Home() {
  return (
    <main>
      <div className="notice" role="note">
        <strong>Not veterinary advice.</strong> Research tool only — see a vet for real decisions.
      </div>

      <header className="site-header container">
        <a className="brand" href="/" aria-label="CatBCS home">
          Cat<span>BCS</span>
        </a>
        <nav aria-label="Primary navigation">
          <a href={GITHUB_URL}>GitHub</a>
        </nav>
      </header>

      <section className="hero">
        <div className="container hero-grid">
          <div className="hero-copy">
            <h1>CatBCS</h1>
            <p className="tagline">
              Estimate your cat&apos;s body condition score from a photo.
            </p>
            <div className="hero-links">
              <a className="btn" href="#try">Try it</a>
            </div>
          </div>

          <div className="hero-media" aria-hidden="true">
            <img src="/catbcs-hero-cat.png" alt="" />
          </div>
        </div>
      </section>

      <section id="try" className="container section try-section">
        <UploadCard />
      </section>

      <footer className="container footer">
        <div>Non-diagnostic research tool.</div>
        <div className="footer-links">
          <a href={GITHUB_URL}>GitHub</a>
          <a href={MODEL_CARD_URL}>Model card</a>
        </div>
      </footer>
    </main>
  );
}
