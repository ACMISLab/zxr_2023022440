cd c:\Users\Administrator\Desktop\TreeQA
python inference.py single --question "What is the radial velocity of the Small Magellanic Cloud?"
python inference.py single --question "The Centrifuge Accommodations Module is part of a space station operated by which country’s agency?"
python inference.py dataset --dataset_name astrorag --output_filename astroRAG_final_result.jsonl 
python C:\Users\Administrator\Desktop\TreeQA\eval\eval.py --input_file C:\Users\Administrator\Desktop\TreeQA\result\ds3_adv_text_only.jsonl
python inference.py single --question "What is the radial velocity of the Small Magellanic Cloud?"