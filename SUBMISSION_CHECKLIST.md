# 📝 MCP Hackathon Submission Checklist

## 1. Prepare Hugging Face Space
- [ ] **Create Space:** Go to [Hugging Face Spaces](https://huggingface.co/spaces) and create a new Space.
  - **SDK:** Gradio
  - **Hardware:** CPU Basic (should be enough, or upgrade if needed for SigLIP)
  - **Visibility:** Public

## 2. Upload Code
- [ ] Push the contents of this folder to your Space's repository.
  - Ensure `.env` is NOT uploaded (it's in `.gitignore`, which is good).
  - Ensure `media` folder IS uploaded so the demo has content to search.
  - **Note:** The `app.py` has been updated to detect if it's running on Spaces.

## 3. Verify Metadata
- [ ] Check `README.md` YAML frontmatter:
  ```yaml
  tags:
  - building-mcp-track-consumer
  - mcp
  ```
  (This has been added for you).

## 4. Required Submission Materials
- [ ] **Demo Video:** Record a 1-5 minute video showing:
  - The MCP server running.
  - Connecting it to Claude Desktop (or another client).
  - Performing searches ("Show me photos of...").
  - **Upload** this video to YouTube or similar, and add the link to your `README.md`.

- [ ] **Social Media Post:**
  - Post about your project on X (Twitter), LinkedIn, etc.
  - **Add the link** to your post in your `README.md`.

- [ ] **Team Members:**
  - Add Hugging Face usernames of all team members to the `README.md`.

## 5. Final Check
- [ ] Register for the hackathon [here](https://huggingface.co/spaces/MCP-1st-Birthday/gradio-hackathon-registration-winter25).
- [ ] Ensure your Space is Public.
- [ ] Test the Space to make sure it runs and indexes the sample media.

Good luck! 🚀
