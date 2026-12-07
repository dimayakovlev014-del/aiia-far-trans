# AVITO Final Project Feedback - AIIA

Feedback on the reviewed draft or repository evidence, not a grade or defence decision.

**C1 - Match the main question to completed evidence.** The fixed-CBF alias test and masking/decoding experiments are useful Ranker diagnostics. They do not answer the proposed LLM versus LambdaMART comparison on identical LightGCN candidates, which was still open in the reviewed Session 3 README. Either use a completed matched experiment as the main question or finish the stated comparison on a shared pool. An all-fallback run cannot measure LLM ranking quality.

**C2 - Provide a final entry point.** Identify the exact final run and link its candidate/model/decoding record, raw responses, parser decisions, served CSV and evaluator output. Distinguish completed verification from planned checks. This feedback is based on the repository, not a Project Feedback PDF; the feedback activity was optional.

## Final submission

Freeze your method on development data. Use the official AVITO 1,000-user package, report all-user nDCG@10 as primary, and label development and FKN scores separately. Report the four classical baselines and **both supplied LLM references: Encoder and Ranker**. The only performance target is to beat the supplied LLM Encoder on unrounded all-user nDCG@10. You do not need to beat the Ranker, Latest Buy, or Latest Buy or Sell. If your method falls short of the Encoder, report the shortfall. Also include the matched control for your claim. Link the exact commit, settings, submitted CSV and evaluator output. In Credit, link evidence of each member's completed contribution.
