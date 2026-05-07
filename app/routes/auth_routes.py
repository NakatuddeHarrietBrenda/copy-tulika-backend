from flask import Blueprint, request, jsonify
from flask_jwt_extended import create_access_token

from app.models.user_model import User
from app import db

auth_bp = Blueprint("auth", __name__)

@auth_bp.route("/")
def home():
    return jsonify({
        "message": "Tulika Tours ML API"
    })

@auth_bp.route("/register", methods=["POST"])
def register():

    data = request.get_json()

    email = data.get("email")
    password = data.get("password")

    existing_user = User.query.filter_by(email=email).first()

    if existing_user:
        return jsonify({
            "error": "User already exists"
        }), 400

    new_user = User(
        email=email,
        password=password
    )

    db.session.add(new_user)
    db.session.commit()

    return jsonify({
        "message": "User registered successfully"
    })

@auth_bp.route("/login", methods=["POST"])
def login():

    data = request.get_json()

    email = data.get("email")
    password = data.get("password")

    user = User.query.filter_by(email=email).first()

    if not user:
        return jsonify({
            "error": "User not found"
        }), 404

    if user.password != password:
        return jsonify({
            "error": "Incorrect password"
        }), 401

    token = create_access_token(identity=user.email)

    return jsonify({
        "message": "Login successful",
        "token": token,
        "user": user.email
    })