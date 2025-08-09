import os
import json
import numpy as np
from typing import List, Dict, Tuple, Optional
from datetime import datetime
from openai import OpenAI
import pandas as pd
from collections import Counter
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Phase2ErrorAnalyzer:
    """
    Phase 2 Error Analysis System for RAG Evaluation Results
    
    This system processes evaluation JSON files from any RAG system and performs:
    1. Failure isolation (filtering low-scoring responses)
    2. Error categorization using LLM
    3. Category analysis and prioritization
    4. Actionable insights generation
    """
    
    def __init__(self, api_key: str, failure_threshold: float = 0.4):
        """
        Initialize the error analyzer.
        
        Args:
            api_key: OpenAI API key
            failure_threshold: Scores below this are considered failures
        """
        self.client = OpenAI(api_key=api_key)
        self.failure_threshold = failure_threshold
        self.evaluation_data = None
        self.failures = []
        self.error_categories = {}
        self.categorized_failures = []
        
    def load_evaluation_results(self, json_file_path: str) -> Dict:
        """
        Load evaluation results from JSON file.
        
        Args:
            json_file_path: Path to the evaluation results JSON file
            
        Returns:
            Loaded evaluation data
        """
        print(f"Loading evaluation results from: {json_file_path}")
        
        if not os.path.exists(json_file_path):
            raise FileNotFoundError(f"Evaluation file not found: {json_file_path}")
        
        with open(json_file_path, 'r', encoding='utf-8') as f:
            self.evaluation_data = json.load(f)
        
        total_questions = len(self.evaluation_data.get("individual_results", []))
        system_type = self.evaluation_data.get("evaluation_metadata", {}).get("system_type", "Unknown RAG System")
        
        print(f"Loaded results for {total_questions} questions from {system_type}")
        return self.evaluation_data
    
    def isolate_failures(self) -> List[Dict]:
        """
        Step 1: Isolate failures by filtering low-scoring responses.
        
        Returns:
            List of failed evaluations
        """
        if not self.evaluation_data:
            raise ValueError("No evaluation data loaded. Call load_evaluation_results() first.")
        
        individual_results = self.evaluation_data.get("individual_results", [])
        
        # Filter failures based on threshold
        self.failures = [
            result for result in individual_results 
            if result.get("evaluation", {}).get("score", 1.0) < self.failure_threshold
        ]
        
        print(f"\n{'='*60}")
        print("STEP 1: FAILURE ISOLATION")
        print(f"{'='*60}")
        print(f"Failure threshold: {self.failure_threshold}")
        print(f"Total questions evaluated: {len(individual_results)}")
        print(f"Questions identified as failures: {len(self.failures)}")
        print(f"Failure rate: {len(self.failures)/len(individual_results)*100:.1f}%")
        
        if len(self.failures) == 0:
            print("No failures found! The system performed well on all questions.")
            return self.failures
        
        # Print some examples of failures
        print(f"\nExample failures:")
        for i, failure in enumerate(self.failures[:3]):
            score = failure.get("evaluation", {}).get("score", 0)
            question = failure.get("question", "")[:60]
            reasoning = failure.get("evaluation", {}).get("reasoning", "")[:80]
            print(f"{i+1}. Score: {score:.2f} | Q: {question}... | Reason: {reasoning}...")
        
        return self.failures
    
    def categorize_errors_with_llm(self, target_categories: int = 5) -> Dict[str, str]:
        """
        Step 2: Use LLM to categorize error reasons into groups.
        
        Args:
            target_categories: Target number of categories (3-6 recommended)
            
        Returns:
            Dictionary mapping category names to descriptions
        """
        if not self.failures:
            raise ValueError("No failures found. Call isolate_failures() first.")
        
        print(f"\n{'='*60}")
        print("STEP 2: ERROR CATEGORIZATION")
        print(f"{'='*60}")
        
        # Extract all error reasoning
        error_reasons = []
        for failure in self.failures:
            evaluation = failure.get("evaluation", {})
            reasoning = evaluation.get("reasoning", "")
            missing_info = evaluation.get("missing_information", "")
            incorrect_info = evaluation.get("incorrect_information", "")
            weaknesses = evaluation.get("weaknesses", "")
            
            # Combine all error information
            combined_error = f"Reasoning: {reasoning} | Missing: {missing_info} | Incorrect: {incorrect_info} | Weaknesses: {weaknesses}"
            error_reasons.append(combined_error)
        
        # Create categorization prompt
        error_reasons_text = "\n".join([f"{i+1}. {reason}" for i, reason in enumerate(error_reasons)])
        
        categorization_prompt = f"""You are an expert in analyzing RAG (Retrieval-Augmented Generation) system failures. 
        
        I have {len(error_reasons)} failed responses from a RAG system evaluation. Please analyze the error patterns and group them into {target_categories} distinct categories that would be most useful for system improvement.

        Error reasons from failed responses:
        {error_reasons_text}

        Please provide {target_categories} error categories that capture the main failure patterns. Focus on categories that would guide specific improvement actions (e.g., retrieval issues, generation problems, knowledge gaps, etc.).

        Respond with a JSON object in this exact format:
        {{
            "categories": {{
                "category_1_name": "Description of what this category represents and why responses fail",
                "category_2_name": "Description of what this category represents and why responses fail",
                "category_3_name": "Description of what this category represents and why responses fail",
                "category_4_name": "Description of what this category represents and why responses fail",
                "category_5_name": "Description of what this category represents and why responses fail"
            }},
            "reasoning": "Brief explanation of why these categories were chosen and how they help prioritize improvements"
        }}
        """
        
        try:
            print(f"Analyzing {len(error_reasons)} error patterns with LLM...")
            
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "system", 
                        "content": "You are an expert in RAG system analysis. Respond only with valid JSON."
                    },
                    {"role": "user", "content": categorization_prompt}
                ],
                temperature=0.1
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Clean JSON response
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
            response_text = response_text.strip()
            
            categorization_result = json.loads(response_text)
            self.error_categories = categorization_result.get("categories", {})
            
            print(f"Generated {len(self.error_categories)} error categories:")
            for i, (category, description) in enumerate(self.error_categories.items(), 1):
                print(f"{i}. {category}: {description}")
            
            print(f"\nCategorization reasoning: {categorization_result.get('reasoning', 'Not provided')}")
            
            return self.error_categories
            
        except Exception as e:
            print(f"Error in LLM categorization: {e}")
            # Fallback categories
            self.error_categories = {
                "Retrieval_Issues": "Failed to retrieve relevant information from documents",
                "Knowledge_Gaps": "Information not present in the knowledge base",
                "Generation_Problems": "Issues with response generation or formatting",
                "Context_Understanding": "Failed to understand query context or intent",
                "Incomplete_Responses": "Responses missing key information or details"
            }
            return self.error_categories
    
    def label_failures_with_categories(self) -> List[Dict]:
        """
        Step 3: Label each failure with the most appropriate category.
        
        Returns:
            List of failures with assigned categories
        """
        if not self.error_categories:
            raise ValueError("No error categories defined. Call categorize_errors_with_llm() first.")
        
        print(f"\n{'='*60}")
        print("STEP 3: LABELING FAILURES WITH CATEGORIES")
        print(f"{'='*60}")
        
        self.categorized_failures = []
        
        # Create category options for the prompt
        category_options = "\n".join([f"- {name}: {desc}" for name, desc in self.error_categories.items()])
        
        print(f"Labeling {len(self.failures)} failures with categories...")
        
        for i, failure in enumerate(self.failures):
            print(f"Processing failure {i+1}/{len(self.failures)}...", end=" ")
            
            # Extract error information
            evaluation = failure.get("evaluation", {})
            question = failure.get("question", "")
            rag_response = failure.get("rag_response", "")
            reasoning = evaluation.get("reasoning", "")
            missing_info = evaluation.get("missing_information", "")
            weaknesses = evaluation.get("weaknesses", "")
            
            # Create labeling prompt
            labeling_prompt = f"""You are categorizing RAG system failures. Based on the error information below, select the SINGLE most appropriate category from the given options.

            Question: {question}
            RAG Response: {rag_response}
            Error Reasoning: {reasoning}
            Missing Information: {missing_info}
            Weaknesses: {weaknesses}

            Available Categories:
            {category_options}

            Respond with only the category name (exactly as listed above) that best describes this failure.
            """
            
            try:
                response = self.client.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {
                            "role": "system", 
                            "content": "You are a RAG system analyst. Respond with only the category name."
                        },
                        {"role": "user", "content": labeling_prompt}
                    ],
                    temperature=0.0
                )
                
                assigned_category = response.choices[0].message.content.strip()
                
                # Validate category
                if assigned_category not in self.error_categories:
                    print(f"Invalid category '{assigned_category}', using fallback")
                    assigned_category = list(self.error_categories.keys())[0]
                
                # Add category to failure
                failure_with_category = failure.copy()
                failure_with_category["assigned_error_category"] = assigned_category
                failure_with_category["category_description"] = self.error_categories[assigned_category]
                
                self.categorized_failures.append(failure_with_category)
                print(f"→ {assigned_category}")
                
            except Exception as e:
                print(f"Error labeling failure {i+1}: {e}")
                # Fallback to first category
                fallback_category = list(self.error_categories.keys())[0]
                failure_with_category = failure.copy()
                failure_with_category["assigned_error_category"] = fallback_category
                failure_with_category["category_description"] = self.error_categories[fallback_category]
                self.categorized_failures.append(failure_with_category)
                print(f"→ {fallback_category} (fallback)")
        
        return self.categorized_failures
    
    def analyze_error_categories(self) -> Dict:
        """
        Step 4: Analyze the distribution of error categories and prioritize improvements.
        
        Returns:
            Analysis results with prioritized improvement areas
        """
        if not self.categorized_failures:
            raise ValueError("No categorized failures found. Call label_failures_with_categories() first.")
        
        print(f"\n{'='*60}")
        print("STEP 4: ERROR CATEGORY ANALYSIS")
        print(f"{'='*60}")
        
        # Count failures by category
        category_counts = Counter([f["assigned_error_category"] for f in self.categorized_failures])
        
        # Calculate percentages and impact
        total_failures = len(self.categorized_failures)
        total_questions = len(self.evaluation_data.get("individual_results", []))
        
        category_analysis = {}
        for category, count in category_counts.items():
            percentage_of_failures = (count / total_failures) * 100
            percentage_of_total = (count / total_questions) * 100
            
            category_analysis[category] = {
                "failure_count": count,
                "percentage_of_failures": percentage_of_failures,
                "percentage_of_total_questions": percentage_of_total,
                "description": self.error_categories.get(category, "No description"),
                "priority_score": percentage_of_failures  # Could be enhanced with impact weighting
            }
        
        # Sort by priority (highest percentage first)
        sorted_categories = sorted(category_analysis.items(), key=lambda x: x[1]["priority_score"], reverse=True)
        
        print("Error Category Distribution:")
        print("-" * 60)
        for i, (category, data) in enumerate(sorted_categories, 1):
            print(f"{i}. {category}")
            print(f"   Failures: {data['failure_count']}/{total_failures} ({data['percentage_of_failures']:.1f}% of failures)")
            print(f"   Impact: {data['percentage_of_total_questions']:.1f}% of all questions")
            print(f"   Description: {data['description']}")
            print()
        
        # Generate improvement recommendations
        top_category = sorted_categories[0][0] if sorted_categories else None
        improvement_recommendations = self._generate_improvement_recommendations(sorted_categories)
        
        analysis_results = {
            "category_analysis": category_analysis,
            "sorted_priorities": sorted_categories,
            "top_priority_category": top_category,
            "improvement_recommendations": improvement_recommendations,
            "summary_stats": {
                "total_failures": total_failures,
                "total_questions": total_questions,
                "failure_rate": (total_failures / total_questions) * 100,
                "categories_identified": len(category_analysis)
            }
        }
        
        return analysis_results
    
    def _generate_improvement_recommendations(self, sorted_categories: List[Tuple]) -> Dict:
        """Generate actionable improvement recommendations based on error analysis."""
        if not sorted_categories:
            return {"message": "No failures found - system performing well!"}
        
        top_3_categories = sorted_categories[:3]
        
        # Category-specific improvement strategies
        improvement_strategies = {
            "Retrieval_Issues": [
                "Improve chunk size and overlap parameters",
                "Enhance embedding model or fine-tune embeddings",
                "Implement semantic chunking strategies",
                "Add query expansion or reformulation",
                "Increase the number of retrieved chunks (k parameter)"
            ],
            "Knowledge_Gaps": [
                "Expand the document corpus with additional sources",
                "Add specialized domain-specific documents",
                "Implement web search augmentation for missing information",
                "Create synthetic Q&A pairs for knowledge gaps",
                "Consider fine-tuning on domain-specific data"
            ],
            "Generation_Problems": [
                "Improve the system prompt with better instructions",
                "Switch to a more capable language model",
                "Add few-shot examples to the prompt",
                "Implement response formatting templates",
                "Adjust temperature and generation parameters"
            ],
            "Context_Understanding": [
                "Improve query preprocessing and normalization",
                "Add query intent classification",
                "Implement multi-step reasoning approaches",
                "Enhance prompt engineering for better context comprehension",
                "Consider query expansion techniques"
            ],
            "Incomplete_Responses": [
                "Increase context window size for more information",
                "Implement response completeness checking",
                "Add multi-turn conversations for follow-up questions",
                "Improve prompt instructions for comprehensive answers",
                "Consider response validation and enhancement steps"
            ]
        }
        
        recommendations = {}
        for i, (category, data) in enumerate(top_3_categories):
            impact = data["percentage_of_failures"]
            strategies = improvement_strategies.get(category, ["Analyze specific failures and implement targeted fixes"])
            
            recommendations[f"priority_{i+1}"] = {
                "category": category,
                "impact_percentage": impact,
                "description": data["description"],
                "recommended_actions": strategies[:3],  # Top 3 strategies
                "implementation_priority": "High" if i == 0 else "Medium" if i == 1 else "Low"
            }
        
        return recommendations
    
    def generate_comprehensive_report(self, output_path: str = None) -> str:
        """
        Generate a comprehensive Phase 2 error analysis report.
        
        Args:
            output_path: Path for the output report file
            
        Returns:
            Path to the generated report
        """
        if not self.categorized_failures:
            raise ValueError("No analysis completed. Run the full pipeline first.")
        
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            system_type = self.evaluation_data.get("evaluation_metadata", {}).get("system_type", "RAG")
            system_type_clean = system_type.replace(" ", "_").replace("-", "_")
            output_path = f"phase2_error_analysis_{system_type_clean}_{timestamp}.json"
        
        # Perform final analysis
        analysis_results = self.analyze_error_categories()
        
        # Compile comprehensive report
        report = {
            "phase2_analysis_metadata": {
                "analysis_timestamp": datetime.now().isoformat(),
                "source_evaluation_file": getattr(self, 'source_file', 'unknown'),
                "original_system_type": self.evaluation_data.get("evaluation_metadata", {}).get("system_type", "Unknown"),
                "failure_threshold": self.failure_threshold,
                "total_questions_analyzed": len(self.evaluation_data.get("individual_results", [])),
                "total_failures_found": len(self.failures),
                "failures_successfully_categorized": len(self.categorized_failures)
            },
            "error_categories_defined": self.error_categories,
            "categorized_failures": self.categorized_failures,
            "category_analysis": analysis_results["category_analysis"],
            "priority_ranking": analysis_results["sorted_priorities"],
            "improvement_recommendations": analysis_results["improvement_recommendations"],
            "summary_statistics": analysis_results["summary_stats"],
            "actionable_insights": self._generate_actionable_insights(analysis_results)
        }
        
        # Save report
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        # Print summary
        self._print_final_summary(analysis_results, output_path)
        
        return output_path
    
    def _generate_actionable_insights(self, analysis_results: Dict) -> Dict:
        """Generate high-level actionable insights from the analysis."""
        total_failures = analysis_results["summary_stats"]["total_failures"]
        total_questions = analysis_results["summary_stats"]["total_questions"]
        top_categories = analysis_results["sorted_priorities"][:2]  # Top 2
        
        # Calculate potential impact of fixing top issues
        top_2_impact = sum([cat[1]["failure_count"] for cat in top_categories])
        potential_improvement = (top_2_impact / total_questions) * 100
        
        insights = {
            "key_findings": [
                f"System has a {analysis_results['summary_stats']['failure_rate']:.1f}% failure rate",
                f"Top 2 error categories account for {(top_2_impact/total_failures)*100:.1f}% of all failures",
                f"Fixing top 2 categories could improve overall performance by {potential_improvement:.1f} percentage points"
            ],
            "immediate_actions": [
                f"Focus on {top_categories[0][0]} - highest impact category",
                "Implement recommended fixes for top priority category first",
                "Monitor improvements and re-evaluate after changes"
            ],
            "success_metrics": [
                f"Target: Reduce {top_categories[0][0]} failures by 50%",
                f"Goal: Improve overall system accuracy from {100-analysis_results['summary_stats']['failure_rate']:.1f}% to {100-analysis_results['summary_stats']['failure_rate']+potential_improvement/2:.1f}%",
                "Measure: Re-run evaluation after implementing fixes"
            ]
        }
        
        return insights
    
    def _print_final_summary(self, analysis_results: Dict, output_path: str):
        """Print a final summary of the Phase 2 analysis."""
        print(f"\n{'='*70}")
        print("PHASE 2 ERROR ANALYSIS COMPLETE")
        print(f"{'='*70}")
        
        stats = analysis_results["summary_stats"]
        print(f"📊 Analysis Summary:")
        print(f"   • Total Questions: {stats['total_questions']}")
        print(f"   • Total Failures: {stats['total_failures']} ({stats['failure_rate']:.1f}%)")
        print(f"   • Categories Identified: {stats['categories_identified']}")
        
        print(f"\n🎯 Top Priority for Improvement:")
        if analysis_results["sorted_priorities"]:
            top_cat = analysis_results["sorted_priorities"][0]
            print(f"   • {top_cat[0]}: {top_cat[1]['failure_count']} failures ({top_cat[1]['percentage_of_failures']:.1f}%)")
            print(f"   • Description: {top_cat[1]['description']}")
        
        print(f"\n💡 Next Steps:")
        print(f"   1. Review detailed recommendations in the report")
        print(f"   2. Implement fixes for the top priority category")
        print(f"   3. Re-run evaluation to measure improvements")
        print(f"   4. Iterate on remaining categories")
        
        print(f"\n📄 Detailed Report: {output_path}")
        print(f"{'='*70}")
    
    def run_complete_phase2_analysis(self, json_file_path: str, output_path: str = None, target_categories: int = 5) -> str:
        """
        Run the complete Phase 2 error analysis pipeline.
        
        Args:
            json_file_path: Path to evaluation results JSON
            output_path: Path for output report
            target_categories: Number of error categories to create
            
        Returns:
            Path to the generated report
        """
        print("🔍 STARTING PHASE 2 ERROR ANALYSIS PIPELINE")
        print("="*60)
        
        # Store source file for reporting
        self.source_file = json_file_path
        
        # Step 1: Load evaluation results
        self.load_evaluation_results(json_file_path)
        
        # Step 2: Isolate failures
        self.isolate_failures()
        
        if len(self.failures) == 0:
            print("✅ No failures found - system performing excellently!")
            return "No analysis needed - system has no failures"
        
        # Step 3: Categorize errors with LLM
        self.categorize_errors_with_llm(target_categories)
        
        # Step 4: Label failures with categories
        self.label_failures_with_categories()
        
        # Step 5: Generate comprehensive report
        report_path = self.generate_comprehensive_report(output_path)
        
        return report_path


def analyze_multiple_rag_systems(evaluation_files: List[str], api_key: str, output_dir: str = "phase2_reports") -> Dict[str, str]:
    """
    Analyze multiple RAG system evaluation files for comparison.
    
    Args:
        evaluation_files: List of paths to evaluation JSON files
        api_key: OpenAI API key
        output_dir: Directory to save analysis reports
        
    Returns:
        Dictionary mapping system names to report paths
    """
    os.makedirs(output_dir, exist_ok=True)
    
    results = {}
    
    for eval_file in evaluation_files:
        print(f"\n{'='*80}")
        print(f"ANALYZING: {os.path.basename(eval_file)}")
        print(f"{'='*80}")
        
        try:
            # Create analyzer for this file
            analyzer = Phase2ErrorAnalyzer(api_key)
            
            # Generate output path
            base_name = os.path.splitext(os.path.basename(eval_file))[0]
            output_path = os.path.join(output_dir, f"phase2_analysis_{base_name}.json")
            
            # Run analysis
            report_path = analyzer.run_complete_phase2_analysis(eval_file, output_path)
            
            results[base_name] = report_path
            
        except Exception as e:
            print(f"❌ Error analyzing {eval_file}: {e}")
            results[base_name] = f"Error: {str(e)}"
    
    return results


def main():
    """Main function to demonstrate Phase 2 analysis."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Please set OPENAI_API_KEY environment variable")
        return
    
    # Example usage - analyze single file
    evaluation_file = "HarrisburgAssignments/ISEM770/final_project/cch_rag_evaluation_results_20250801_211941.json"  # Update with your file
    
    if not os.path.exists(evaluation_file):
        print(f"Evaluation file not found: {evaluation_file}")
        print("Please run Phase 1 evaluation first or update the file path")
        return
    
    try:
        # Run Phase 2 analysis
        analyzer = Phase2ErrorAnalyzer(api_key, failure_threshold=0.4)
        report_path = analyzer.run_complete_phase2_analysis(evaluation_file)
        
        print(f"\n✅ Phase 2 analysis completed!")
        print(f"📄 Report saved to: {report_path}")
        
    except Exception as e:
        print(f"❌ Error in Phase 2 analysis: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()