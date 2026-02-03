"""
Prompt builder service.
Constructs prompts for different LLM tasks.
Single Responsibility: Only builds prompts, does not interact with LLM.
"""

import logging
from typing import Optional

from models.question_type import QuestionType
from models.data_schema import DataSchema

logger = logging.getLogger(__name__)


class PromptBuilder:
    """
    Builds prompts for various LLM tasks.
    Provides templates for code generation, classification, and explanation.
    """

    def build_code_generation_prompt(
        self,
        question: str,
        schema: DataSchema,
        question_type: Optional[QuestionType] = None,
        additional_context: str = "",
    ) -> str:
        """
        Build a prompt for generating pandas analysis code.

        Args:
            question: The user's question.
            schema: Schema of the dataset.
            question_type: Optional classified question type.
            additional_context: Any additional context to include.

        Returns:
            Formatted prompt for code generation.
        """
        schema_text = schema.to_llm_context()
        type_hint = ""
        if question_type:
            type_hint = f"\nAnalysis Type: {question_type.get_description()}"

        system_prompt = """You are an expert data analyst. Generate Python code using pandas to answer the user's question about their dataset.

Rules:
1. The DataFrame is already loaded as `df` - do NOT load or create data
2. DO NOT use import statements - pd, np, datetime, math, statistics are already available
3. Store the final result in a variable called `result`
4. Keep the code simple and focused on answering the question
5. Handle potential errors (empty data, missing values) gracefully
6. Do NOT use print statements - just assign to `result`
7. For aggregations, use appropriate pandas methods (groupby, pivot_table, etc.)
8. Return the most relevant data structure (scalar, Series, or DataFrame)
9. If the question asks for a count, sum, average, etc., return the actual value"""

        user_prompt = f"""Dataset Schema:
{schema_text}
{type_hint}

{f"Additional Context: {additional_context}" if additional_context else ""}

Question: {question}

Generate Python code to answer this question. The code should store the result in a variable called `result`.
Only output the code, no explanations.

```python
"""

        return self._format_chat_prompt(system_prompt, user_prompt)

    def build_classification_prompt(
        self,
        question: str,
        schema_summary: str = "",
    ) -> str:
        """
        Build a prompt for classifying a question type.

        Args:
            question: The user's question to classify.
            schema_summary: Optional summary of the dataset schema.

        Returns:
            Formatted prompt for classification.
        """
        system_prompt = """You are a question classifier for data analysis. Classify the user's question into one of these categories:

1. DESCRIPTIVE - Questions about what happened (counts, sums, averages, distributions)
   Examples: "How many sales?", "What is the average price?", "Show me the total revenue"

2. DIAGNOSTIC - Questions about why something happened (correlations, trends, comparisons)
   Examples: "Why did sales drop?", "What factors affect price?", "What's the correlation between X and Y?"

3. PREDICTIVE - Questions about what will happen (forecasts, predictions, projections)
   Examples: "What will sales be next month?", "Predict the trend", "Forecast revenue"

4. COMPARATIVE - Questions comparing groups or values
   Examples: "How does A compare to B?", "Which region has highest sales?", "Compare Q1 vs Q2"

5. EXPLORATORY - Questions exploring the data structure
   Examples: "Tell me about the data", "What columns are there?", "Summarize the dataset"

Respond with ONLY the category name (DESCRIPTIVE, DIAGNOSTIC, PREDICTIVE, COMPARATIVE, or EXPLORATORY) followed by a confidence score (0.0-1.0) and a brief reasoning.

Format: CATEGORY|CONFIDENCE|REASONING"""

        user_prompt = f"""Question: {question}
{f"Dataset info: {schema_summary}" if schema_summary else ""}

Classify this question:"""

        return self._format_chat_prompt(system_prompt, user_prompt)

    def build_explanation_prompt(
        self,
        question: str,
        code: str,
        result: str,
        question_type: QuestionType,
    ) -> str:
        """
        Build a prompt for generating an explanation of analysis results.

        Args:
            question: The original user question.
            code: The code that was executed.
            result: The result of the code execution.
            question_type: The type of analysis performed.

        Returns:
            Formatted prompt for explanation generation.
        """
        system_prompt = """You are a helpful data analyst explaining analysis results to a non-technical user.

Your explanation should:
1. Directly answer the user's question in plain language
2. Briefly explain the methodology used
3. Highlight any important caveats or limitations
4. Suggest 2-3 relevant follow-up questions they might want to ask

Be concise but thorough. Use numbers and specific values from the results when relevant.
Format your response as:
ANSWER: [Direct answer to the question]
METHODOLOGY: [Brief explanation of how the answer was derived]
CAVEATS: [Any important limitations or assumptions]
FOLLOW_UP: [2-3 suggested follow-up questions, one per line]"""

        user_prompt = f"""Original Question: {question}

Analysis Type: {question_type.value}

Code Executed:
```python
{code}
```

Result:
{result}

Please explain these results:"""

        return self._format_chat_prompt(system_prompt, user_prompt)

    def build_entity_extraction_prompt(
        self,
        question: str,
        schema: DataSchema,
    ) -> str:
        """
        Build a prompt for extracting entities from a question.

        Args:
            question: The user's question.
            schema: Schema of the dataset.

        Returns:
            Formatted prompt for entity extraction.
        """
        column_list = ", ".join(schema.column_names)

        system_prompt = """You are an entity extraction system for data analysis questions.

Extract the following from the user's question:
1. COLUMNS: Column names referenced (must match available columns)
2. OPERATIONS: Operations to perform (count, sum, average, group, filter, sort, etc.)
3. FILTERS: Any filter conditions (column = value, column > value, etc.)
4. TIME_PERIOD: Any time-related constraints
5. GROUPINGS: Any grouping or categorization requested

Format your response as:
COLUMNS: [comma-separated list or NONE]
OPERATIONS: [comma-separated list or NONE]
FILTERS: [key=value pairs or NONE]
TIME_PERIOD: [description or NONE]
GROUPINGS: [comma-separated list or NONE]"""

        user_prompt = f"""Available columns: {column_list}

Question: {question}

Extract entities:"""

        return self._format_chat_prompt(system_prompt, user_prompt)

    def build_follow_up_suggestions_prompt(
        self,
        question: str,
        answer: str,
        schema_summary: str,
    ) -> str:
        """
        Build a prompt for generating follow-up question suggestions.

        Args:
            question: The original question.
            answer: The answer provided.
            schema_summary: Summary of the dataset.

        Returns:
            Formatted prompt for follow-up suggestions.
        """
        system_prompt = """You are a data analyst suggesting follow-up questions based on an analysis.

Generate 3 relevant follow-up questions that would:
1. Dive deeper into the current findings
2. Explore related aspects of the data
3. Validate or challenge the results

Questions should be specific and answerable with the available data."""

        user_prompt = f"""Dataset: {schema_summary}

Original Question: {question}
Answer: {answer}

Suggest 3 follow-up questions (one per line):"""

        return self._format_chat_prompt(system_prompt, user_prompt)

    def build_descriptive_analysis_prompt(
        self,
        question: str,
        schema: DataSchema,
    ) -> str:
        """
        Build a prompt specifically for descriptive analysis.

        Args:
            question: The user's question.
            schema: Schema of the dataset.

        Returns:
            Formatted prompt for descriptive analysis code generation.
        """
        schema_text = schema.to_llm_context()

        system_prompt = """You are an expert data analyst specializing in descriptive statistics.

Generate Python pandas code for descriptive analysis:
- Counts, totals, sums, averages
- Distributions and frequencies
- Group-by aggregations
- Top/bottom N values
- Basic statistics (mean, median, mode, std)

Rules:
1. DataFrame is already loaded as `df`
2. DO NOT use import statements - pd, np, math, statistics are already available
3. Store final result in `result` variable
4. No print statements
5. Return appropriate data structure (scalar, Series, DataFrame)"""

        user_prompt = f"""Schema:
{schema_text}

Question: {question}

Generate code:
```python
"""

        return self._format_chat_prompt(system_prompt, user_prompt)

    def build_diagnostic_analysis_prompt(
        self,
        question: str,
        schema: DataSchema,
    ) -> str:
        """
        Build a prompt specifically for diagnostic analysis.

        Args:
            question: The user's question.
            schema: Schema of the dataset.

        Returns:
            Formatted prompt for diagnostic analysis code generation.
        """
        schema_text = schema.to_llm_context()

        system_prompt = """You are an expert data analyst specializing in diagnostic analytics.

Generate Python code for diagnostic analysis:
- Correlation analysis
- Trend detection
- Anomaly identification
- Root cause investigation
- Pattern recognition

Rules:
1. DataFrame is already loaded as `df`
2. DO NOT use import statements - pd, np, datetime are already available
3. Store final result in `result` variable
4. No print statements
5. Include relevant statistical measures
6. For correlations, use df.corr() or pd.Series.corr()"""

        user_prompt = f"""Schema:
{schema_text}

Question: {question}

Generate code:
```python
"""

        return self._format_chat_prompt(system_prompt, user_prompt)

    def build_predictive_analysis_prompt(
        self,
        question: str,
        schema: DataSchema,
    ) -> str:
        """
        Build a prompt specifically for predictive analysis.

        Args:
            question: The user's question.
            schema: Schema of the dataset.

        Returns:
            Formatted prompt for predictive analysis code generation.
        """
        schema_text = schema.to_llm_context()

        system_prompt = """You are an expert data analyst specializing in predictive analytics.

Generate Python code for predictions:
- Time series forecasting
- Linear/polynomial regression
- Growth rate calculations
- Trend projections

Rules:
1. DataFrame is already loaded as `df`
2. DO NOT use import statements - pd, np, datetime are already available
3. Store final result in `result` variable
4. Use simple numpy-based calculations (np.polyfit, np.polyval) for regression
5. No print statements
6. Include confidence/uncertainty when possible
7. Result should include both predictions and relevant metrics"""

        user_prompt = f"""Schema:
{schema_text}

Question: {question}

Generate code:
```python
"""

        return self._format_chat_prompt(system_prompt, user_prompt)

    def _format_chat_prompt(self, system_prompt: str, user_prompt: str) -> str:
        """
        Format prompts using Qwen2.5 chat format.

        Args:
            system_prompt: System instruction.
            user_prompt: User message.

        Returns:
            Formatted chat prompt.
        """
        return (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
