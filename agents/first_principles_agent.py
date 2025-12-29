from typing import List, Optional
from pydantic import BaseModel
from llms import LLM


class SubQuestion(BaseModel):
    """A subquestion in the decomposition."""
    question: str
    reasoning: str  # Why this subquestion is needed


class Decomposition(BaseModel):
    """Structured output for question decomposition."""
    subquestions: List[SubQuestion]


class FirstPrinciplesAgent:
    """Agent that breaks down complex questions into fundamental subquestions."""
    
    def __init__(self, model: str = "gpt-4o", max_subquestions: int = 10):
        """
        Initialize the First Principles Agent.
        
        Args:
            model: Model to use (default: gpt-4o)
            max_subquestions: Maximum number of subquestions to generate (default: 10)
        """
        self.llm = LLM(model=model)
        self.max_subquestions = max_subquestions
        self.web_search_tool = [{"type": "web_search"}]
    
    def decompose(self, question: str) -> List[str]:
        """
        Break down a question into fundamental subquestions using first principles reasoning.
        
        Args:
            question: The main question to decompose
        
        Returns:
            List of subquestion strings
        """
        instructions = (
            f"Break down the following question into its fundamental components using first principles reasoning. "
            f"Identify the core concepts and subquestions needed to answer it. "
            f"Generate at most {self.max_subquestions} subquestions. "
            f"Each subquestion should be independent and answerable."
        )
        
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
        
        return subquestions[:self.max_subquestions]
    
    def search_subquestion(self, subquestion: str) -> str:
        """
        Search for information to answer a subquestion.
        
        Args:
            subquestion: The subquestion to search for
        
        Returns:
            Answer text from web search
        """
        response = self.llm.chat(
            input=subquestion,
            tools=self.web_search_tool
        )
        
        return response.get("output_text", "")
    
    def synthesize(self, original_question: str, subquestion_answers: List[str]) -> str:
        """
        Synthesize answers from subquestions into a final answer.
        
        Args:
            original_question: The original question
            subquestion_answers: List of answers to subquestions
        
        Returns:
            Final synthesized answer
        """
        context = "\n\n".join([
            f"Subquestion {i+1} answer: {answer}"
            for i, answer in enumerate(subquestion_answers)
        ])
        
        instructions = (
            "Synthesize the provided answers to subquestions into a comprehensive, "
            "well-structured answer to the original question. Use first principles reasoning "
            "to connect the information logically."
        )
        
        input_text = f"Original question: {original_question}\n\nAnswers to subquestions:\n{context}"
        
        response = self.llm.chat(
            input=input_text,
            instructions=instructions
        )
        
        return response.get("output_text", "")
    
    def run(self, question: str) -> str:
        """
        Execute the agent: decompose, search, and synthesize.
        
        Args:
            question: The question to answer
        
        Returns:
            Final answer
        """
        # Step 1: Decompose into subquestions
        subquestions = self.decompose(question)
        
        if not subquestions:
            return "Unable to decompose the question into subquestions."
        
        # Step 2: Search for each subquestion
        subquestion_answers = []
        for subq in subquestions:
            answer = self.search_subquestion(subq)
            subquestion_answers.append(answer)
        
        # Step 3: Synthesize final answer
        final_answer = self.synthesize(question, subquestion_answers)
        
        return final_answer

