from typing import List, Optional
from pydantic import BaseModel
from llms import LLM
from tracing import TraceLogger


class SubQuestion(BaseModel):
    """A subquestion in the decomposition."""
    question: str
    reasoning: str  # Why this subquestion is needed


class Decomposition(BaseModel):
    """Structured output for question decomposition."""
    subquestions: List[SubQuestion]


class FirstPrinciplesAgent:
    """Agent that breaks down complex questions into fundamental subquestions."""
    
    def __init__(self, model: str = "gpt-4o", max_subquestions: int = 10, trace_logger: Optional[TraceLogger] = None, verbose: bool = False):
        """
        Initialize the First Principles Agent.
        
        Args:
            model: Model to use (default: gpt-4o)
            max_subquestions: Maximum number of subquestions to generate (default: 10)
            trace_logger: Optional TraceLogger instance. If None, creates a new one.
            verbose: If True, print trace events to console (default: False)
        """
        self.llm = LLM(model=model)
        self.max_subquestions = max_subquestions
        self.web_search_tool = [{"type": "web_search"}]
        self.trace_logger = trace_logger or TraceLogger(verbose=verbose)
    
    def decompose(self, question: str) -> List[str]:
        """
        Break down a question into fundamental subquestions using first principles reasoning.
        
        Args:
            question: The main question to decompose
        
        Returns:
            List of subquestion strings
        """
        self.trace_logger.log("DECOMPOSE", f"Breaking down question: {question}")
        
        instructions = f"""
            You are a first-principles research agent.

            Task:
            1) Restate the problem as a system in the real world (not as a text question).
            2) List the irreducible primitives/mechanisms that govern the system.
            3) List explicit assumptions you are making (mark uncertain ones).
            4) Derive a causal/mechanistic pathway: what would have to change for the goal to be achieved.
            5) Generate at most {self.max_subquestions} independent, answerable subquestions that close the largest knowledge gaps in (2)-(4).
            Prefer subquestions that can be verified by evidence (papers, reputable sources), not speculative brainstorming.
        """
        
        response = self.llm.chat(
            input=question,
            instructions=instructions,
            text_format=Decomposition
        )
        
        # Extract subquestions from structured output
        subquestions = []
        if response.get("output"):
            for item in response["output"]:
                if hasattr(item, "content") and item.content:
                    for content in item.content:
                        if hasattr(content, "parsed") and content.parsed:
                            decomposition = content.parsed
                            subquestions = [sq.question for sq in decomposition.subquestions]
                            break
        
        self.trace_logger.log("DECOMPOSE", f"Generated {len(subquestions)} subquestions", 
                             {"subquestions": subquestions})
        
        return subquestions[:self.max_subquestions]
    
    def search_subquestion(self, subquestion: str, index: Optional[int] = None) -> str:
        """
        Search for information to answer a subquestion.
        
        Args:
            subquestion: The subquestion to search for
            index: Optional index of the subquestion (for tracing)
        
        Returns:
            Answer text from web search
        """
        if index is not None:
            self.trace_logger.log("SEARCH", f"Searching subquestion {index + 1}: {subquestion}")
        else:
            self.trace_logger.log("SEARCH", f"Searching: {subquestion}")
        
        instructions = (
            "You are a research assistant. Use web search to find current, factual information "
            "to answer the question. Search for reliable sources and provide a clear, evidence-based answer. "
            "Include relevant details and cite your sources."
        )
        
        response = self.llm.chat(
            input=subquestion,
            instructions=instructions,
            tools=self.web_search_tool
        )
        
        answer = response.get("output_text", "")
        sources = response.get("sources", [])
        
        answer_preview = answer[:100] + "..." if len(answer) > 100 else answer
        log_data = {"answer_preview": answer_preview}
        if sources:
            log_data["sources"] = [{"url": s.url if hasattr(s, "url") else str(s)} for s in sources[:3]]  # Log first 3 sources
        
        self.trace_logger.log("SEARCH", "Search completed", log_data)
        
        # Include sources in the answer if available (model may or may not include them in text)
        if sources:
            source_urls = [s.url if hasattr(s, "url") else str(s) for s in sources]
            answer_with_sources = f"{answer}\n\nSources:\n" + "\n".join([f"- {url}" for url in source_urls])
            return answer_with_sources
        
        return answer
    
    def synthesize(self, original_question: str, subquestions: List[str], subquestion_answers: List[str]) -> str:
        """
        Synthesize answers from subquestions into a final answer.
        
        Args:
            original_question: The original question
            subquestions: List of subquestions
            subquestion_answers: List of answers to subquestions
        
        Returns:
            Final synthesized answer
        """
        self.trace_logger.log("SYNTHESIZE", f"Synthesizing {len(subquestion_answers)} answers into final response")
        
        context = "\n\n".join([
            f"Subquestion {i+1}: {subq}\nAnswer: {answer}"
            for i, (subq, answer) in enumerate(zip(subquestions, subquestion_answers))
        ])
        
        instructions = f"""
            You are a first-principles research agent continuing your analysis.

            You have broken down the original question into fundamental subquestions and gathered evidence-based answers.
            Now synthesize these answers into a comprehensive response to the original question.

            Task:
            1) Review the original question and the subquestions with their answers.
            2) Identify the fundamental principles and mechanisms that connect the subquestion answers.
            3) Build up the final answer from these basic truths, ensuring logical coherence.
            4) Structure the answer clearly, directly addressing the original question.
            5) Use first-principles reasoning: derive conclusions from fundamental facts, not assumptions.

            Ensure the synthesis maintains the rigor and evidence-based approach of first-principles research.
        """
        
        input_text = f"Original question: {original_question}\n\nSubquestions and their answers:\n{context}"
        
        response = self.llm.chat(
            input=input_text,
            instructions=instructions
        )
        
        final_answer = response.get("output_text", "")
        self.trace_logger.log("SYNTHESIZE", "Synthesis completed")
        
        return final_answer
    
    def run(self, question: str) -> str:
        """
        Execute the agent: decompose, search, and synthesize.
        
        Args:
            question: The question to answer
        
        Returns:
            Final answer
        """
        self.trace_logger.log("START", f"Starting agent run for question: {question}")
        
        # Step 1: Decompose into subquestions
        subquestions = self.decompose(question)
        
        if not subquestions:
            self.trace_logger.log("ERROR", "Unable to decompose the question into subquestions.")
            self.trace_logger.save()
            return "Unable to decompose the question into subquestions."
        
        # Step 2: Search for each subquestion
        subquestion_answers = []
        for i, subq in enumerate(subquestions):
            answer = self.search_subquestion(subq, index=i)
            subquestion_answers.append(answer)
        
        # Step 3: Synthesize final answer
        final_answer = self.synthesize(question, subquestions, subquestion_answers)
        
        self.trace_logger.log("COMPLETE", "Agent run completed successfully")
        self.trace_logger.save()
        
        return final_answer


if __name__ == "__main__":
    # Test the First Principles Agent
    print("=" * 60)
    print("Testing First Principles Agent")
    print("=" * 60)
    
    # Use a cheaper model (gpt-4o-mini is cheaper than gpt-4o)
    agent = FirstPrinciplesAgent(
        model="gpt-5",
        max_subquestions=5,  # Limit to 5 for testing
        verbose=True  # Enable verbose logging
    )
    
    # Test question
    question = "How can I make my grey hair get back its natural color?"
    
    print(f"\nQuestion: {question}\n")
    answer = agent.run(question)
    
    print("\n" + "=" * 60)
    print("Final Answer:")
    print("=" * 60)
    print(answer)
    print("\n" + "=" * 60)

