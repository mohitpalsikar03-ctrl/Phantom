import json
import os
import uuid
import boto3
from datetime import datetime, timezone

# Initialize AWS Clients
bedrock_us = boto3.client("bedrock-runtime", region_name="us-east-1")
bedrock_local = boto3.client("bedrock-runtime", region_name="ap-southeast-2")
location = boto3.client("location")
sns = boto3.client("sns")
dynamodb = boto3.resource("dynamodb")

USERS_TABLE = os.environ.get("USERS_TABLE", "PhantomUsers")
INCIDENTS_TABLE = os.environ.get("INCIDENTS_TABLE", "PhantomIncidents")
PLACE_INDEX_NAME = os.environ.get("PLACE_INDEX_NAME", "PhantomPlaceIndex")


def lambda_handler(event, context):
    try:
        raw_body = event.get("body", "{}") if isinstance(event, dict) else "{}"
        body = json.loads(raw_body) if isinstance(raw_body, str) else (raw_body or event)

        user_id = body.get("user_id", "user_101")
        lat = float(body.get("latitude", 22.5585))
        lon = float(body.get("longitude", 75.7625))
        transcript_text = (body.get("transcript") or "").strip()

        if not transcript_text:
            return response(400, {"error": "Transcript is empty"})

        # 1. Fetch User Profile & Registered Secret Code-Phrase
        default_user = {
            "user_id": user_id,
            "name": "Ananya Sharma",
            "secret_phrase": body.get("secret_phrase", "aapki belt red kyu hai"),
            "sns_topic_arn": os.environ.get("SNS_TOPIC_ARN", "")
        }
        try:
            user_res = dynamodb.Table(USERS_TABLE).get_item(Key={"user_id": user_id})
            user = user_res.get("Item", default_user)
        except Exception:
            user = default_user

        secret_phrase = body.get("secret_phrase") or user.get("secret_phrase", "aapki belt red kyu hai")
        user_name = user.get("name", "Ananya Sharma")
        sns_topic_arn = user.get("sns_topic_arn") or os.environ.get("SNS_TOPIC_ARN", "")

        # 2. Analyze Threat & Covert Duress Context with Amazon Bedrock
        ai_assessment = analyze_threat_safe(transcript_text, secret_phrase)
        severity = ai_assessment.get("severity", "LOW").upper()
        is_threat = ai_assessment.get("is_threat", False)

        if not is_threat or severity == "LOW":
            return response(200, {
                "status": "SAFE",
                "transcript": transcript_text,
                "assessment": ai_assessment
            })

        # 3. Reverse Geocode Coordinates & Locate Nearest 112 Unit
        address, nearest_police = get_location_context(lat, lon)

        # 4. Log Confirmed Incident in Amazon DynamoDB
        incident_id = f"INC-{uuid.uuid4().hex[:8].upper()}"
        timestamp = datetime.now(timezone.utc).isoformat()
        db_status = "SAVED"
        try:
            dynamodb.Table(INCIDENTS_TABLE).put_item(Item={
                "incident_id": incident_id,
                "user_id": user_id,
                "timestamp": timestamp,
                "severity": severity,
                "transcript": transcript_text,
                "ai_summary": ai_assessment.get("summary", ""),
                "address": address,
                "nearest_police": nearest_police,
                "coordinates": f"{lat},{lon}"
            })
        except Exception as db_err:
            db_status = f"SKIPPED ({str(db_err)[:60]})"

        # 5. Dispatch Real-Time Emergency Alert via Amazon SNS
        maps_link = f"https://maps.google.com/?q={lat},{lon}"
        alert_message = (
            f"URGENT 112 PHANTOM ALERT [{severity}]\n"
            f"Person: {user_name}\n"
            f"Situation: {ai_assessment.get('summary')}\n"
            f"Location: {address}\n"
            f"Live Map: {maps_link}\n"
            f"Nearest Police: {nearest_police}\n"
            f"Incident ID: {incident_id}"
        )

        sns_status = "NO_TOPIC_CONFIGURED"
        if sns_topic_arn:
            try:
                sns.publish(
                    TopicArn=sns_topic_arn,
                    Subject=f"112 EMERGENCY ALERT: {user_name} needs immediate help!",
                    Message=alert_message
                )
                sns_status = "EMAIL_SENT"
            except Exception as sns_err:
                sns_status = f"SNS_ERROR: {str(sns_err)}"

        return response(200, {
            "status": "ALERT_TRIGGERED",
            "incident_id": incident_id,
            "severity": severity,
            "db_status": db_status,
            "sns_status": sns_status,
            "transcript": transcript_text,
            "assessment": ai_assessment,
            "location": {
                "address": address,
                "nearest_police": nearest_police,
                "maps_link": maps_link
            }
        })

    except Exception as e:
        return response(500, {"error": str(e)})


def analyze_threat_safe(transcript: str, secret_phrase: str) -> dict:
    system_prompt = (
        "You are an emergency threat detection AI for a 112 women's safety system in India. "
        "Analyze the spoken transcript against the user's registered secret distress code-phrase, "
        "covert duress phrases (e.g. 'paani chahiye', 'khana order karna hai'), "
        "and explicit distress calls (e.g. 'bachao', 'help me', 'chhod do'). "
        "Ignore casual conversation or laughter. "
        "Respond ONLY with valid JSON containing keys: "
        "'is_threat' (boolean), 'code_phrase_matched' (boolean), "
        "'severity' ('LOW', 'MEDIUM', or 'CRITICAL'), and "
        "'summary' (1-2 sentence crisp alert message for 112 emergency responders)."
    )
    user_prompt = (
        f"Registered Secret Code-Phrase: \"{secret_phrase}\"\n"
        f"Live Audio Transcript: \"{transcript}\"\n\n"
        "Determine if the secret phrase was spoken or if the speaker is in immediate danger."
    )

    attempts = [
        (bedrock_us, "us.amazon.nova-lite-v1:0"),
        (bedrock_local, "apac.amazon.nova-lite-v1:0"),
        (bedrock_us, "amazon.nova-lite-v1:0")
    ]
    last_err = ""
    for client, model_id in attempts:
        try:
            res = client.converse(
                modelId=model_id,
                system=[{"text": system_prompt}],
                messages=[{"role": "user", "content": [{"text": user_prompt}]}],
                inferenceConfig={"temperature": 0.1, "maxTokens": 250}
            )
            raw_text = res["output"]["message"]["content"][0]["text"].strip()
            if raw_text.startswith("```"):
                raw_text = raw_text.strip("`").replace("json", "", 1).strip()
            return json.loads(raw_text)
        except Exception as e:
            last_err = str(e)

    clean = transcript.lower()
    sec = secret_phrase.lower().strip()
    duress_words = ["bachao", "help me", "save me", "chhod do", "mat maro", "paani chahiye", "khana order"]
    code_hit = bool(sec and sec in clean)
    threat_hit = code_hit or any(w in clean for w in duress_words)
    return {
        "is_threat": threat_hit,
        "code_phrase_matched": code_hit,
        "severity": "CRITICAL" if threat_hit else "LOW",
        "summary": (
            f"Secret distress code/duress phrase detected in transcript: '{transcript}'."
            if threat_hit else f"Normal conversation detected (Fallback mode: {last_err[:50]})."
        )
    }


def get_location_context(lat: float, lon: float) -> tuple[str, str]:
    try:
        geo_res = location.search_place_index_for_position(
            IndexName=PLACE_INDEX_NAME, Position=[lon, lat], MaxResults=1
        )
        address = geo_res["Results"][0]["Place"].get("Label", f"Lat {lat}, Lon {lon}") if geo_res.get("Results") else f"Lat {lat}, Lon {lon}"
        police_res = location.search_place_index_for_text(
            IndexName=PLACE_INDEX_NAME, Text="Police Station", BiasPosition=[lon, lat], MaxResults=1
        )
        nearest_police = police_res["Results"][0]["Place"].get("Label", "112 Nearest PCR Unit") if police_res.get("Results") else "112 Nearest PCR Unit"
        return address, nearest_police
    except Exception:
        return f"Lat {lat}, Lon {lon}", "112 Nearest Police Station"


def response(status_code: int, body: dict) -> dict:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body)
    }
